// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "providers/uring_storage.h"

#include <sys/eventfd.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <system_error>
#include <utility>
#include <vector>

#include "base/check.h"
#include "platform/io_uring.h"
#include "providers/storage.h"

namespace llmp::providers {
namespace {

constexpr std::size_t kRequiredAlignment = 4096;

}  // namespace

std::expected<std::unique_ptr<UringStorage>, std::error_code> UringStorage::Create(
    std::size_t depth) {
  if (depth == 0 || depth > 4096) {
    return std::unexpected(std::make_error_code(std::errc::invalid_argument));
  }
  // Room for every request, a cancellation of each, and the wake read.
  auto ring = platform::IoUring::Create(static_cast<unsigned>((depth * 2) + 1));
  if (!ring) {
    return std::unexpected(ring.error());
  }
  // Blocking: a nonblocking eventfd would complete the wake read at once.
  const int wake_fd = ::eventfd(0, EFD_CLOEXEC);
  if (wake_fd < 0) {
    return std::unexpected(std::error_code(errno, std::generic_category()));
  }
  return std::make_unique<UringStorage>(*std::move(ring), depth, wake_fd);
}

std::expected<std::unique_ptr<Storage>, std::error_code> OpenStorage(std::size_t depth) {
  auto created = UringStorage::Create(depth);
  if (!created) {
    return std::unexpected(created.error());
  }
  return std::unique_ptr<Storage>(std::move(*created));
}

UringStorage::FlatTokenSet::FlatTokenSet(std::size_t max_entries) {
  const std::size_t cap = std::bit_ceil(std::max<std::size_t>(max_entries * 2, 16));
  slots_.assign(cap, kWakeToken);
  mask_ = cap - 1;
}

bool UringStorage::FlatTokenSet::contains(std::uint64_t token) const noexcept {
  if (size_ == 0 || token == kWakeToken) {
    return false;
  }
  std::size_t idx = Hash(token) & mask_;
  while (true) {
    const std::uint64_t slot = slots_[idx];
    if (slot == token) {
      return true;
    }
    if (slot == kWakeToken) {
      return false;
    }
    idx = (idx + 1) & mask_;
  }
}

void UringStorage::FlatTokenSet::insert(std::uint64_t token) noexcept {
  std::size_t idx = Hash(token) & mask_;
  while (true) {
    const std::uint64_t slot = slots_[idx];
    if (slot == token) {
      return;
    }
    if (slot == kWakeToken) {
      slots_[idx] = token;
      ++size_;
      return;
    }
    idx = (idx + 1) & mask_;
  }
}

void UringStorage::FlatTokenSet::erase(std::uint64_t token) noexcept {
  if (size_ == 0 || token == kWakeToken) {
    return;
  }
  std::size_t idx = Hash(token) & mask_;
  while (true) {
    const std::uint64_t slot = slots_[idx];
    if (slot == kWakeToken) {
      return;
    }
    if (slot == token) {
      std::size_t hole = idx;
      std::size_t cur = (hole + 1) & mask_;
      while (slots_[cur] != kWakeToken) {
        const std::size_t home = Hash(slots_[cur]) & mask_;
        if (((cur - home) & mask_) >= ((cur - hole) & mask_)) {
          slots_[hole] = slots_[cur];
          hole = cur;
        }
        cur = (cur + 1) & mask_;
      }
      slots_[hole] = kWakeToken;
      --size_;
      return;
    }
    idx = (idx + 1) & mask_;
  }
}

UringStorage::UringStorage(platform::IoUring ring, std::size_t depth, int wake_fd)
    : ring_(std::move(ring)),
      depth_(depth),
      in_flight_(depth),
      scratch_(ring_.completion_entries()),
      wake_fd_(wake_fd) {}

UringStorage::~UringStorage() {
  base::Check(in_flight_.empty() && cancels_in_flight_ == 0,
              "a storage ring destroyed with requests in flight");
  // The wake read is ours: end it and reap it before the ring and the
  // eventfd go, since closing the ring does not stop it writing wake_count_.
  if (wake_armed_) {
    Signal();
  }
  while (wake_armed_) {
    last_error_.clear();
    Enter(1);
    const std::size_t reaped = ring_.Reap(scratch_);
    for (std::size_t i = 0; i < reaped; ++i) {
      base::Check(scratch_[i].user_data == kWakeToken,
                  "a storage ring destroyed with requests in flight");
      wake_armed_ = false;
    }
    base::Check(reaped > 0 || !last_error_, "the storage ring cannot reap its wake read");
  }
  base::Check(ring_.unconsumed() == 0 && ring_.prepared() == 0,
              "a storage ring destroyed with requests in flight");
  (void)::close(wake_fd_);
}

void UringStorage::Signal() const {
  const std::uint64_t one = 1;
  ssize_t written = 0;
  do {
    written = ::write(wake_fd_, &one, sizeof(one));
  } while (written < 0 && errno == EINTR);
}

void UringStorage::Wake() {
  // Coalesced: one write until the lane reaps the wake read.
  if (!woken_.exchange(true, std::memory_order_seq_cst)) {
    Signal();
  }
}

bool UringStorage::ArmWake() {
  if (!wake_armed_) {
    if (!ring_.PrepareRead(wake_fd_, &wake_count_, sizeof(wake_count_), 0, kWakeToken)) {
      return false;
    }
    wake_armed_ = true;
  }
  return true;
}

Submission UringStorage::Hand() {
  // Once published, a request reaches the kernel on this or a later
  // Submit(): if the kernel has not consumed it yet, its outcome is not
  // known, but it is in flight either way.
  Enter(0);
  return ring_.unconsumed() == 0 ? Submission::kAccepted : Submission::kUnknown;
}

void UringStorage::Enter(unsigned wait_for) {
  if (auto entered = ring_.Submit(wait_for); !entered) {
    last_error_ = entered.error();
  }
}

bool UringStorage::PrepareOne(const IoRequest& request) {
  if (in_flight_.size() >= depth_ || (request.token & kCancelBit) != 0 ||
      (request.token | kCancelBit) == kWakeToken || in_flight_.contains(request.token) ||
      cancelling_.contains(request.token)) {
    return false;
  }
  if (!request.segments.empty()) {
    // Vectored: the iovecs stay here until the completion, since the
    // kernel may read them only when it consumes the entry.
    if (request.segments.size() > kMaxSegments) {
      return false;
    }
    std::vector<iovec> vectors;
    vectors.reserve(request.segments.size());
    std::uint64_t total = 0;
    for (const IoSegment& segment : request.segments) {
      if (segment.memory == nullptr || segment.length == 0) {
        return false;
      }
      vectors.push_back(iovec{.iov_base = segment.memory, .iov_len = segment.length});
      total += segment.length;
    }
    if (total != request.length) {
      return false;  // `length` is the segments' sum (storage.h)
    }
    // Kept before the entry is prepared: once prepared, it will reach the
    // kernel. (A token's iovecs go with its completion, and the token is
    // not in flight, so none are kept for it.)
    const auto [kept, inserted] = vectors_.emplace(request.token, std::move(vectors));
    if (!inserted) {
      return false;
    }
    const auto count = static_cast<unsigned>(kept->second.size());
    const bool prepared = request.kind == IoKind::kRead
                              ? ring_.PrepareReadVectored(request.fd, kept->second.data(), count,
                                                          request.offset, request.token)
                              : ring_.PrepareWriteVectored(request.fd, kept->second.data(), count,
                                                           request.offset, request.token);
    if (!prepared) {
      vectors_.erase(kept);  // the ring had no room: nothing reaches the kernel
      return false;
    }
    in_flight_.insert(request.token);
    return true;
  }
  if (request.memory == nullptr || request.length == 0) {
    return false;
  }
  std::optional<std::uint16_t> fixed_index;
  const auto req_addr = reinterpret_cast<std::uintptr_t>(request.memory);
  const auto req_len = static_cast<std::uintptr_t>(request.length);
  for (std::size_t i = 0; i < registered_buffers_.size(); ++i) {
    const auto buf_addr = reinterpret_cast<std::uintptr_t>(registered_buffers_[i].base);
    const auto buf_len = static_cast<std::uintptr_t>(registered_buffers_[i].length);
    if (req_addr >= buf_addr && (req_addr + req_len) <= (buf_addr + buf_len)) {
      fixed_index = static_cast<std::uint16_t>(i);
      break;
    }
  }
  bool prepared = false;
  if (fixed_index.has_value()) {
    prepared = request.kind == IoKind::kRead
                   ? ring_.PrepareReadFixed(request.fd, request.memory, request.length,
                                            request.offset, *fixed_index, request.token)
                   : ring_.PrepareWriteFixed(request.fd, request.memory, request.length,
                                             request.offset, *fixed_index, request.token);
    if (prepared) {
      ++fixed_submissions_;
    }
  } else {
    prepared = request.kind == IoKind::kRead
                   ? ring_.PrepareRead(request.fd, request.memory, request.length, request.offset,
                                       request.token)
                   : ring_.PrepareWrite(request.fd, request.memory, request.length, request.offset,
                                        request.token);
  }
  if (!prepared) {
    return false;
  }
  in_flight_.insert(request.token);
  return true;
}

Submission UringStorage::Submit(const IoRequest& request) {
  if (!PrepareOne(request)) {
    return Submission::kNotStarted;
  }
  return Hand();
}

std::size_t UringStorage::SubmitBatch(std::span<const IoRequest> requests,
                                      std::span<Submission> out) {
  std::ranges::fill(out, Submission::kNotStarted);
  const std::size_t n = std::min(requests.size(), out.size());
  std::size_t prepared = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (!PrepareOne(requests[i])) {
      break;
    }
    ++prepared;
  }
  if (prepared == 0) {
    return 0;
  }
  const Submission outcome = Hand();
  for (std::size_t i = 0; i < prepared; ++i) {
    out[i] = outcome;
  }
  return prepared;
}

std::expected<void, std::error_code> UringStorage::RegisterBuffers(
    std::span<const IoSegment> buffers) {
  if (in_flight() != 0) {
    return std::unexpected(std::make_error_code(std::errc::device_or_resource_busy));
  }
  if (!registered_buffers_.empty()) {
    auto unreg = ring_.UnregisterBuffers();
    registered_buffers_.clear();
    if (!unreg) {
      return std::unexpected(unreg.error());
    }
  }
  if (buffers.empty()) {
    return {};
  }
  if (buffers.size() > kMaxSegments) {
    return std::unexpected(std::make_error_code(std::errc::invalid_argument));
  }
  for (const IoSegment& segment : buffers) {
    const auto addr = reinterpret_cast<std::uintptr_t>(segment.memory);
    if (segment.memory == nullptr || segment.length == 0 || (addr % kRequiredAlignment != 0) ||
        (segment.length % kRequiredAlignment != 0)) {
      return std::unexpected(std::make_error_code(std::errc::invalid_argument));
    }
  }
  std::vector<iovec> iovs;
  iovs.reserve(buffers.size());
  for (const IoSegment& segment : buffers) {
    iovs.push_back(iovec{.iov_base = segment.memory, .iov_len = segment.length});
  }
  auto reg = ring_.RegisterBuffers(iovs.data(), static_cast<unsigned>(iovs.size()));
  if (!reg) {
    return std::unexpected(reg.error());
  }
  registered_buffers_.reserve(buffers.size());
  for (const IoSegment& segment : buffers) {
    registered_buffers_.push_back({.base = segment.memory, .length = segment.length});
  }
  return {};
}

Submission UringStorage::Cancel(std::uint64_t token) {
  if (!in_flight_.contains(token) || cancels_in_flight_ >= depth_ ||
      !ring_.PrepareCancel(token, token | kCancelBit)) {
    return Submission::kNotStarted;
  }
  ++cancels_in_flight_;
  ++cancelling_[token];
  return Hand();
}

std::size_t UringStorage::Harvest(std::span<IoCompletion> out, bool wait) {
  // Waits only with the wake read armed, so Wake can end the wait; with no
  // room to arm it, it does not wait.
  if (wait && (!in_flight_.empty() || cancels_in_flight_ > 0) && ArmWake()) {
    Enter(1);
  } else if (ring_.unconsumed() > 0 || ring_.prepared() > 0) {
    Enter(0);
  }
  std::size_t produced = 0;
  while (produced < out.size()) {
    const std::size_t room = std::min(out.size() - produced, scratch_.size());
    const std::size_t reaped = ring_.Reap(std::span(scratch_).first(room));
    if (reaped == 0) {
      break;
    }
    for (std::size_t i = 0; i < reaped; ++i) {
      const platform::Completion& completion = scratch_[i];
      if (completion.user_data == kWakeToken) {
        // Cleared before the lane looks for commands again: a wake after
        // this writes the eventfd again.
        wake_armed_ = false;
        woken_.store(false, std::memory_order_seq_cst);
        continue;
      }
      if ((completion.user_data & kCancelBit) != 0) {
        --cancels_in_flight_;  // the cancellation's own result: never reported
        const std::uint64_t target = completion.user_data & ~kCancelBit;
        if (--cancelling_[target] == 0) {
          cancelling_.erase(target);
        }
        continue;
      }
      in_flight_.erase(completion.user_data);
      vectors_.erase(completion.user_data);  // the kernel is done with them
      out[produced++] = IoCompletion{.token = completion.user_data, .result = completion.result};
    }
  }
  return produced;
}

}  // namespace llmp::providers
