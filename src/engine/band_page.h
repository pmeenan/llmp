// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_ENGINE_BAND_PAGE_H_
#define LLMP_ENGINE_BAND_PAGE_H_
#include <algorithm>
#include <memory>
#include <span>
#include <vector>

#include "artifact/artifact.h"
#include "scheduler/scheduler.h"
namespace llmp::engine {
// Clip the two compact band streams against one destination page. A
// clipped rectangle needs at most a leading fragment, whole rows and a
// trailing fragment. Each read remains within the aligned physical group.
struct BandPage {
  std::vector<scheduler::LandedRead> reads;
  std::vector<std::uint32_t> shards;
  std::uint64_t transferred = 0;
  std::uint64_t address = 0;
  void Append(std::span<const artifact::BandRun> runs, std::uint64_t group, std::uint64_t page) {
    address = page;
    for (const auto& run : runs) {
      const auto start = group + run.destination;
      if (!run.width) {
        const auto lo = std::max(start, page);
        const auto hi = std::min(start + run.bytes, page + artifact::kChunkBytes);
        if (lo < hi && !reads.empty()) {
          auto& read = reads.back();
          read.pieces.at(read.piece_count++) = {
              .destination = lo, .length = base::Bytes(hi - lo), .zero = true};
        } else if (lo < hi) {
          leading_zero = hi - page;
        }
        continue;
      }
      const auto pitch = run.source_pitch ? run.width : 2 * run.width;
      const auto source_pitch = run.source_pitch ? run.source_pitch : run.width;
      const auto rows = run.bytes / run.width;
      if (start >= page + artifact::kChunkBytes) continue;
      auto row = page > start ? (page - start) / pitch : 0;
      if (row >= rows) continue;
      auto emit = [&](std::uint64_t skip, std::uint64_t width, std::uint64_t height) {
        while (height) {
          const auto file = run.file + row * source_pitch + skip;
          const auto offset = file % artifact::kFileAlignment;
          const auto capacity = artifact::kChunkBytes - offset;
          const auto copied = std::min(width, capacity);
          const auto batch = std::min(height, 1 + (capacity - copied) / source_pitch);
          const auto length = copied * batch;
          const auto span = (batch - 1) * source_pitch + copied;
          auto& request = reads.emplace_back();
          request.read = {.fd = -1,
                          .offset = file - offset,
                          .memory = nullptr,
                          .length = ((span + offset + artifact::kFileAlignment - 1) /
                                     artifact::kFileAlignment) *
                                    artifact::kFileAlignment};
          request.piece_count = 1;
          auto& piece = request.pieces[0];
          piece = {.slot_offset = offset,
                   .destination = start + row * pitch + skip,
                   .length = base::Bytes(length)};
          if (batch > 1) {
            piece.width = copied;
            piece.height = batch;
            piece.src_pitch = source_pitch;
            piece.dst_pitch = pitch;
          }
          transferred += request.read.length;
          shards.push_back(run.shard);
          if (copied < width) {
            // A full-page row beginning off the direct-I/O boundary needs
            // a second aligned read. Such a row occupies this page alone.
            skip += copied;
            width -= copied;
            continue;
          }
          row += batch;
          height -= batch;
        }
      };
      if (start + row * pitch < page) {
        auto skip = page - (start + row * pitch);
        if (skip >= run.width)
          ++row;
        else
          emit(skip, std::min(run.width - skip, artifact::kChunkBytes), 1);
      }
      if (row >= rows || start + row * pitch >= page + artifact::kChunkBytes) continue;
      auto available = page + artifact::kChunkBytes - (start + row * pitch);
      if (available >= run.width)
        emit(0, run.width, std::min(rows - row, 1 + (available - run.width) / pitch));
      if (row < rows && start + row * pitch < page + artifact::kChunkBytes)
        emit(0, std::min(run.width, page + artifact::kChunkBytes - (start + row * pitch)), 1);
    }
  }
  std::uint64_t leading_zero = 0;
  bool Seal(scheduler::PageSource& source, std::uint32_t& shard,
            std::vector<std::uint32_t>& extra) {
    if (reads.empty()) {
      if (!leading_zero) return false;
      source.zero = true;
      source.destination = address;
      source.read.length = artifact::kChunkBytes;
      source.piece_count = 0;
      return true;
    }
    if (leading_zero) {
      auto& read = reads.front();
      read.pieces.at(read.piece_count++) = {
          .destination = address, .length = base::Bytes(leading_zero), .zero = true};
    }
    source.read = reads.front().read;
    source.destination = 0;
    source.pieces = reads.front().pieces;
    source.piece_count = reads.front().piece_count;
    if (reads.size() > 1)
      source.additional = std::make_shared<const std::vector<scheduler::LandedRead>>(
          reads.begin() + 1, reads.end());
    shard = shards.front();
    extra.assign(shards.begin() + 1, shards.end());
    return true;
  }
};

}  // namespace llmp::engine
#endif
