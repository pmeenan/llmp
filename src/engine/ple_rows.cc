// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "engine/ple_rows.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <format>
#include <limits>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "engine/support.h"
#include "providers/storage.h"

namespace llmp::engine {

namespace {

constexpr std::uint64_t kChunk = std::uint64_t{2} << 20U;

using support::Error;

std::uint64_t Down(std::uint64_t v, std::uint64_t to) { return v / to * to; }

}  // namespace

std::expected<PleRowPlan, std::string> PlanPleRows(const PleTable& table,
                                                   std::span<const std::int32_t> rows,
                                                   std::uint64_t landing_capacity,
                                                   std::uint64_t max_slots,
                                                   std::uint64_t max_read) {
  if (table.row_bytes == 0 || table.rows == 0 || max_read < 2 * kPleBlock ||
      max_read % kPleBlock != 0 || table.file_offset < table.chunk_file_offset ||
      table.chunk_file_offset % kPleBlock != 0 || table.file_offset > table.file_bytes ||
      max_read > std::numeric_limits<std::uint32_t>::max() ||
      table.rows > (table.file_bytes - table.file_offset) / table.row_bytes) {
    return Error("an n-gram table the row reads cannot address");
  }
  std::vector<std::int32_t> distinct(rows.begin(), rows.end());
  for (const std::int32_t r : distinct) {
    if (r < 0 || std::cmp_greater_equal(r, table.rows)) {
      return Error(std::format("n-gram row {} is outside the table's {} rows", r, table.rows));
    }
  }
  std::ranges::sort(distinct);
  const auto [end, last] = std::ranges::unique(distinct);
  distinct.erase(end, last);
  if (distinct.size() > max_slots ||
      distinct.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    return Error(std::format("{} distinct n-gram rows, more than the {} row slots", distinct.size(),
                             max_slots));
  }
  PleRowPlan plan;
  plan.slots.reserve(rows.size());
  plan.reads.reserve(rows.size());
  for (const std::int32_t r : rows) {
    plan.slots.push_back(
        static_cast<std::int32_t>(std::ranges::lower_bound(distinct, r) - distinct.begin()));
  }
  // Reads over the rows in file order, blocks that touch or overlap merged.
  std::vector<std::size_t> read_of(rows.size());
  std::int64_t last_chunk = -1;
  for (std::size_t i = 0; i < distinct.size(); ++i) {
    const std::uint64_t start =
        table.file_offset + (static_cast<std::uint64_t>(distinct[i]) * table.row_bytes);
    const std::uint64_t a = Down(start, kPleBlock);
    std::uint64_t rounded_end = 0;
    if (__builtin_add_overflow(start + table.row_bytes, kPleBlock - 1, &rounded_end))
      return Error("an n-gram row's rounded end overflows");
    const std::uint64_t b = Down(rounded_end, kPleBlock);
    if (b - a > max_read)
      return Error("an n-gram row's block span exceeds the maximum direct read");
    if (b > table.file_bytes) {
      return Error("an n-gram row's blocks pass the end of its group's stored range");
    }
    if (!plan.reads.empty()) {
      PleRead& back = plan.reads.back();
      const std::uint64_t back_end = back.file_offset + back.length;
      if (a <= back_end && std::max(b, back_end) - back.file_offset <= max_read) {
        back.length = std::max(b, back_end) - back.file_offset;
        read_of[i] = plan.reads.size() - 1;
      } else {
        plan.reads.push_back({.file_offset = a, .length = b - a, .landing = 0});
        read_of[i] = plan.reads.size() - 1;
      }
    } else {
      plan.reads.push_back({.file_offset = a, .length = b - a, .landing = 0});
      read_of[i] = 0;
    }
    // Whole-chunk accounting: the chunks holding the row's first and last
    // byte (rows ascend, so chunks do too).
    for (const std::uint64_t at : {start, start + table.row_bytes - 1}) {
      const auto chunk = static_cast<std::int64_t>((at - table.chunk_file_offset) / kChunk);
      if (chunk != last_chunk) {
        ++plan.extents;
        last_chunk = chunk;
      }
    }
  }
  for (PleRead& read : plan.reads) {
    read.landing = plan.landing_bytes;
    if (__builtin_add_overflow(plan.landing_bytes, read.length, &plan.landing_bytes))
      return Error("the n-gram rows' landing size overflows");
  }
  if (plan.landing_bytes > landing_capacity) {
    return Error(std::format("the n-gram rows' reads need {} bytes, more than the landing's {}",
                             plan.landing_bytes, landing_capacity));
  }
  plan.sources.reserve(rows.size());
  for (std::size_t i = 0; i < distinct.size(); ++i) {
    const PleRead& read = plan.reads[read_of[i]];
    const std::uint64_t start =
        table.file_offset + (static_cast<std::uint64_t>(distinct[i]) * table.row_bytes);
    plan.sources.push_back(read.landing + (start - read.file_offset));
  }
  plan.useful_bytes = distinct.size() * table.row_bytes;
  return plan;
}

std::expected<PleRowReuseReport, std::string> MeasurePleRowReuse(
    const PleTable& table, std::span<const std::span<const std::int32_t>> chunks,
    std::uint64_t max_read) {
  PleRowReuseReport report;
  report.chunk_count = chunks.size();
  if (chunks.empty()) {
    return report;
  }
  std::unordered_set<std::int32_t> global_rows;
  std::unordered_set<std::uint64_t> global_blocks;

  for (const auto& chunk : chunks) {
    report.total_lookups += chunk.size();
    if (chunk.empty()) {
      continue;
    }
    const auto plan =
        PlanPleRows(table, chunk, PleLandingBound(chunk.size()), chunk.size(), max_read);
    if (!plan.has_value()) {
      return std::unexpected(plan.error());
    }
    report.sum_within_chunk_distinct_rows += plan->sources.size();
    report.sum_within_chunk_landing_bytes += plan->landing_bytes;

    for (const std::int32_t r : chunk) {
      global_rows.insert(r);
    }
    for (const auto& read : plan->reads) {
      for (std::uint64_t off = read.file_offset; off < read.file_offset + read.length;
           off += kPleBlock) {
        global_blocks.insert(off / kPleBlock);
      }
    }
  }

  report.global_distinct_rows = global_rows.size();
  report.cross_chunk_repeated_rows =
      report.sum_within_chunk_distinct_rows > report.global_distinct_rows
          ? report.sum_within_chunk_distinct_rows - report.global_distinct_rows
          : 0;

  report.global_distinct_block_bytes = static_cast<std::uint64_t>(global_blocks.size()) * kPleBlock;
  report.cross_chunk_repeated_block_bytes =
      report.sum_within_chunk_landing_bytes > report.global_distinct_block_bytes
          ? report.sum_within_chunk_landing_bytes - report.global_distinct_block_bytes
          : 0;

  return report;
}

std::expected<PleRowReuseReport, std::string> MeasurePleRowReuse(
    const PleTable& table, std::span<const std::vector<std::int32_t>> chunks,
    std::uint64_t max_read) {
  std::vector<std::span<const std::int32_t>> spans;
  spans.reserve(chunks.size());
  for (const auto& c : chunks) {
    spans.push_back(c);
  }
  return MeasurePleRowReuse(table, spans, max_read);
}

void PleRowReadAhead::Begin(providers::Storage& storage, int fd, const PleRowPlan& plan,
                            std::byte* landing) {
  storage_ = &storage;
  fd_ = fd;
  plan_ = &plan;
  landing_ = landing;
  next_ = 0;
  in_flight_ = 0;
  active_ = true;
  failure_.clear();
  progressed_ = std::chrono::steady_clock::now();
  if (plan.reads.empty()) {
    active_ = false;
    return;
  }
  SubmitQueued();
}

void PleRowReadAhead::SubmitQueued() {
  if (storage_ == nullptr || plan_ == nullptr || !failure_.empty()) {
    return;
  }
  while (next_ < plan_->reads.size() && in_flight_ < storage_->depth()) {
    const PleRead& read = plan_->reads[next_];
    const auto submitted = storage_->Submit({.token = next_,
                                             .kind = providers::IoKind::kRead,
                                             .fd = fd_,
                                             .offset = read.file_offset,
                                             .memory = landing_ + read.landing,
                                             .length = static_cast<std::uint32_t>(read.length),
                                             .segments = {}});
    if (submitted == providers::Submission::kNotStarted) {
      break;
    }
    ++next_;
    ++in_flight_;
  }
}

bool PleRowReadAhead::Pump() {
  if (!active_) {
    return true;
  }
  if (storage_ == nullptr || plan_ == nullptr) {
    active_ = false;
    return true;
  }
  std::array<providers::IoCompletion, 64> done{};
  const std::size_t got = storage_->Harvest(done, false);
  if (got > 0) {
    progressed_ = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < got; ++i) {
      if (in_flight_ > 0) {
        --in_flight_;
      }
      const std::uint64_t token = done.at(i).token;
      if (token >= plan_->reads.size() ||
          std::cmp_not_equal(done.at(i).result, plan_->reads[token].length)) {
        if (failure_.empty()) {
          failure_ = std::format("an n-gram row read returned {}", done.at(i).result);
        }
      }
    }
    if (!failure_.empty()) {
      next_ = plan_->reads.size();
    }
  }
  SubmitQueued();
  if (in_flight_ == 0 && (next_ >= plan_->reads.size() || !failure_.empty())) {
    active_ = false;
    return true;
  }
  return false;
}

void PleRowReadAhead::Cancel() {
  if (plan_ != nullptr) {
    next_ = plan_->reads.size();
  }
  if (storage_ != nullptr) {
    std::array<providers::IoCompletion, 64> done{};
    while (storage_->Harvest(done, false) != 0) {
    }
    in_flight_ = storage_->in_flight();
  } else {
    in_flight_ = 0;
  }
  active_ = (in_flight_ != 0);
}

std::expected<void, std::string> PleRowReadAhead::Wait(std::chrono::milliseconds stall) {
  if (!active_) {
    if (!failure_.empty()) {
      return support::Error(failure_);
    }
    return {};
  }
  if (storage_ == nullptr || plan_ == nullptr) {
    active_ = false;
    return {};
  }
  std::array<providers::IoCompletion, 64> done{};
  while (next_ < plan_->reads.size() || in_flight_ > 0) {
    SubmitQueued();
    if (in_flight_ == 0) {
      if (!failure_.empty() || next_ >= plan_->reads.size()) {
        break;
      }
      failure_ = "no n-gram row read could be submitted";
      break;
    }
    const std::size_t got = storage_->Harvest(done, false);
    if (got == 0) {
      std::this_thread::yield();
      if (std::chrono::steady_clock::now() - progressed_ > stall) {
        return support::Error(std::format("{} n-gram row reads made no progress in {} ms",
                                          in_flight_, stall.count()));
      }
      continue;
    }
    progressed_ = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < got; ++i) {
      --in_flight_;
      const std::uint64_t token = done.at(i).token;
      if (token >= plan_->reads.size() ||
          std::cmp_not_equal(done.at(i).result, plan_->reads[token].length)) {
        if (failure_.empty()) {
          failure_ = std::format("an n-gram row read returned {}", done.at(i).result);
        }
      }
    }
    if (!failure_.empty()) {
      next_ = plan_->reads.size();
    }
  }
  active_ = false;
  if (!failure_.empty()) {
    return support::Error(failure_);
  }
  return {};
}

std::expected<void, std::string> ReadPleRows(providers::Storage& storage, int fd,
                                             const PleRowPlan& plan, std::byte* landing,
                                             std::chrono::milliseconds stall) {
  PleRowReadAhead ahead;
  ahead.Begin(storage, fd, plan, landing);
  return ahead.Wait(stall);
}

void PublishDeviceRowRequest(const DeviceRowMailboxView& mailbox, std::uint64_t seq,
                             std::span<const std::int32_t> rows) {
  if (mailbox.header == nullptr) {
    return;
  }
  const std::uint32_t count = rows.size() > std::numeric_limits<std::uint32_t>::max()
                                  ? std::numeric_limits<std::uint32_t>::max()
                                  : static_cast<std::uint32_t>(rows.size());
  const std::uint32_t to_copy = std::min(count, mailbox.max_rows);
  if (mailbox.requested_rows != nullptr && to_copy > 0) {
    std::copy_n(rows.data(), to_copy, mailbox.requested_rows);
  }
  mailbox.header->row_count = count;
  mailbox.header->request_seq.store(seq, std::memory_order_release);
}

std::expected<PleRowPlan, std::string> ServiceDeviceRowMailbox(
    const DeviceRowMailboxView& mailbox, std::uint64_t expected_seq, const PleTable& table,
    providers::Storage& storage, int fd, std::byte* landing, std::uint64_t landing_capacity,
    std::chrono::milliseconds stall) {
  if (mailbox.header == nullptr) {
    return support::Error("null mailbox header");
  }
  const auto start = std::chrono::steady_clock::now();
  while (mailbox.header->request_seq.load(std::memory_order_acquire) != expected_seq) {
    std::this_thread::yield();
    if (std::chrono::steady_clock::now() - start > stall) {
      return support::Error(
          std::format("timed out waiting for mailbox request seq {}", expected_seq));
    }
  }

  const std::uint32_t row_count = mailbox.header->row_count;
  if (row_count > mailbox.max_rows) {
    mailbox.header->status = -1;
    mailbox.header->ready_seq.store(expected_seq, std::memory_order_release);
    return support::Error(
        std::format("requested {} rows exceeds mailbox capacity {}", row_count, mailbox.max_rows));
  }
  if (row_count == 0) {
    mailbox.header->distinct_count = 0;
    mailbox.header->status = 0;
    mailbox.header->ready_seq.store(expected_seq, std::memory_order_release);
    return PleRowPlan{};
  }
  if (mailbox.requested_rows == nullptr) {
    mailbox.header->status = -1;
    mailbox.header->ready_seq.store(expected_seq, std::memory_order_release);
    return support::Error("mailbox requested_rows buffer is null");
  }

  const auto plan =
      PlanPleRows(table, std::span<const std::int32_t>(mailbox.requested_rows, row_count),
                  landing_capacity, mailbox.max_rows);
  if (!plan.has_value()) {
    mailbox.header->status = -1;
    mailbox.header->ready_seq.store(expected_seq, std::memory_order_release);
    return support::Error(plan.error());
  }

  const auto read = ReadPleRows(storage, fd, *plan, landing, stall);
  if (!read.has_value()) {
    mailbox.header->status = -1;
    mailbox.header->ready_seq.store(expected_seq, std::memory_order_release);
    return support::Error(read.error());
  }

  if (mailbox.slots_out != nullptr) {
    std::copy(plan->slots.begin(), plan->slots.end(), mailbox.slots_out);
  }
  if (mailbox.sources_out != nullptr) {
    std::copy(plan->sources.begin(), plan->sources.end(), mailbox.sources_out);
  }
  mailbox.header->distinct_count = static_cast<std::uint32_t>(plan->sources.size());
  mailbox.header->status = 0;
  mailbox.header->ready_seq.store(expected_seq, std::memory_order_release);
  return *plan;
}

}  // namespace llmp::engine
