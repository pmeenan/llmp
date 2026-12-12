// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "memory/suballocator.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "base/bytes.h"
#include "base/check.h"

namespace llmp::memory {

std::string ToString(SuballocError error) {
  switch (error) {
    case SuballocError::kInvalid:
      return "invalid suballocation request";
    case SuballocError::kOverflow:
      return "suballocation arithmetic overflow";
    case SuballocError::kOutOfMemory:
      return "no contiguous hole or whole physical extent can satisfy the request";
    case SuballocError::kUnknownBlock:
      return "stale or unknown suballocation block";
    case SuballocError::kUnknownSlab:
      return "stale or unknown suballocation slab";
    case SuballocError::kDoesNotFit:
      return "budget cannot drop below physically occupied backing";
    case SuballocError::kExhausted:
      return "suballocator slot table is exhausted";
  }
  return "unknown suballocator error";
}

ExtentSuballocator::ExtentSuballocator(Bytes extent_size, Bytes alignment, Bytes budget)
    : extent_size_(extent_size), alignment_(alignment), budget_(budget) {
  base::Check(extent_size_.value() > 0 && alignment_.value() > 0 &&
                  extent_size_.value() % alignment_.value() == 0,
              "extent_size must be a non-zero multiple of alignment");
}

std::optional<Bytes> ExtentSuballocator::AlignUp(Bytes size) const {
  if (size == Bytes()) {
    return Bytes();
  }
  const std::uint64_t rem = size.value() % alignment_.value();
  if (rem == 0) {
    return size;
  }
  return size.Plus(Bytes(alignment_.value() - rem));
}

std::optional<Bytes> ExtentSuballocator::PhysicalSpanFor(Bytes aligned) const {
  if (aligned <= extent_size_) {
    return extent_size_;
  }
  const std::uint64_t rem = aligned.value() % extent_size_.value();
  if (rem == 0) {
    return aligned;
  }
  return aligned.Plus(Bytes(extent_size_.value() - rem));
}

bool ExtentSuballocator::CanFit(Bytes size) const {
  if (size == Bytes()) {
    return false;
  }
  const std::optional<Bytes> aligned = AlignUp(size);
  if (!aligned) {
    return false;
  }
  bool hole_fits = false;
  slabs_.ForEach([&](SlabId /*id*/, const SlabRecord& slab) {
    if (hole_fits) {
      return;
    }
    for (const Hole& hole : slab.holes) {
      if (hole.size >= *aligned) {
        hole_fits = true;
        return;
      }
    }
  });
  if (hole_fits) {
    return true;
  }
  const std::optional<Bytes> span = PhysicalSpanFor(*aligned);
  if (!span) {
    return false;
  }
  const std::optional<Bytes> after = physical_occupied_.Plus(*span);
  return after.has_value() && *after <= budget_;
}

bool ExtentSuballocator::CanFitPhysicalExtents(std::size_t count) const {
  if (count == 0) {
    return true;
  }
  std::uint64_t total = 0;
  if (__builtin_mul_overflow(static_cast<std::uint64_t>(count), extent_size_.value(), &total)) {
    return false;
  }
  const std::optional<Bytes> after = physical_occupied_.Plus(Bytes(total));
  return after.has_value() && *after <= budget_;
}

std::expected<Suballocation, SuballocError> ExtentSuballocator::Allocate(Bytes size) {
  if (size == Bytes()) {
    return std::unexpected(SuballocError::kInvalid);
  }
  const std::optional<Bytes> aligned = AlignUp(size);
  if (!aligned) {
    return std::unexpected(SuballocError::kOverflow);
  }

  // Best-fit search across existing slabs' single contiguous holes.
  std::optional<SlabId> best_slab;
  std::size_t best_hole_index = 0;
  Bytes best_hole_size;
  Bytes best_hole_offset;
  slabs_.ForEach([&](SlabId slab_id, const SlabRecord& slab) {
    for (std::size_t i = 0; i < slab.holes.size(); ++i) {
      const Hole& hole = slab.holes[i];
      if (hole.size < *aligned) {
        continue;
      }
      if (!best_slab || hole.size < best_hole_size ||
          (hole.size == best_hole_size &&
           (slab_id < *best_slab || (slab_id == *best_slab && hole.offset < best_hole_offset)))) {
        best_slab = slab_id;
        best_hole_index = i;
        best_hole_size = hole.size;
        best_hole_offset = hole.offset;
      }
    }
  });

  if (best_slab) {
    SlabRecord* slab = slabs_.Find(*best_slab);
    base::Check(slab != nullptr, "best-fit slab vanished");
    const Bytes offset = slab->holes[best_hole_index].offset;
    const BlockId block_id = blocks_.Insert(BlockRecord{
        .slab = *best_slab,
        .offset = offset,
        .requested = size,
        .allocated = *aligned,
    });
    if (!block_id.valid()) {
      return std::unexpected(SuballocError::kExhausted);
    }
    Hole& hole = slab->holes[best_hole_index];
    if (hole.size == *aligned) {
      slab->holes.erase(slab->holes.begin() + static_cast<std::ptrdiff_t>(best_hole_index));
    } else {
      hole.offset = hole.offset.Plus(*aligned).value();
      hole.size = hole.size.Minus(*aligned).value();
    }
    ++slab->live_blocks;
    live_requested_ = live_requested_.Plus(size).value();
    live_allocated_ = live_allocated_.Plus(*aligned).value();
    hole_bytes_ = hole_bytes_.Minus(*aligned).value();
    return Suballocation{
        .id = block_id,
        .slab = *best_slab,
        .offset = offset,
        .requested = size,
        .allocated = *aligned,
    };
  }

  // No contiguous hole fits: allocate whole physical extent(s) from budget.
  const std::optional<Bytes> span = PhysicalSpanFor(*aligned);
  if (!span) {
    return std::unexpected(SuballocError::kOverflow);
  }
  const std::optional<Bytes> after = physical_occupied_.Plus(*span);
  if (!after || *after > budget_) {
    return std::unexpected(SuballocError::kOutOfMemory);
  }

  SlabRecord new_slab{.size = *span, .holes = {}, .live_blocks = 1, .pin_count = 0};
  const Bytes trailing = span->Minus(*aligned).value();
  if (trailing > Bytes()) {
    new_slab.holes.push_back(Hole{.offset = *aligned, .size = trailing});
  }
  const SlabId slab_id = slabs_.Insert(std::move(new_slab));
  if (!slab_id.valid()) {
    return std::unexpected(SuballocError::kExhausted);
  }
  const BlockId block_id = blocks_.Insert(BlockRecord{
      .slab = slab_id,
      .offset = Bytes(),
      .requested = size,
      .allocated = *aligned,
  });
  if (!block_id.valid()) {
    (void)slabs_.Erase(slab_id);
    return std::unexpected(SuballocError::kExhausted);
  }
  physical_occupied_ = *after;
  live_requested_ = live_requested_.Plus(size).value();
  live_allocated_ = live_allocated_.Plus(*aligned).value();
  hole_bytes_ = hole_bytes_.Plus(trailing).value();
  return Suballocation{
      .id = block_id,
      .slab = slab_id,
      .offset = Bytes(),
      .requested = size,
      .allocated = *aligned,
  };
}

void ExtentSuballocator::ReleaseSlab(SlabId slab_id, const SlabRecord& slab) {
  base::Check(slab.live_blocks == 0 && slab.pin_count == 0,
              "cannot release a slab that still has live blocks or is pinned");
  physical_occupied_ = physical_occupied_.Minus(slab.size).value();
  hole_bytes_ = hole_bytes_.Minus(slab.size).value();
  base::Check(slabs_.Erase(slab_id), "releasing unknown slab");
}

std::expected<void, SuballocError> ExtentSuballocator::Free(BlockId id) {
  const BlockRecord* found = blocks_.Find(id);
  if (found == nullptr) {
    return std::unexpected(SuballocError::kUnknownBlock);
  }
  const BlockRecord record = *found;
  SlabRecord* slab = slabs_.Find(record.slab);
  base::Check(slab != nullptr && slab->live_blocks > 0, "block names missing or empty slab");

  // Insert freed range into slab's sorted hole list and coalesce neighbors.
  const Hole freed{.offset = record.offset, .size = record.allocated};
  auto pos = std::ranges::lower_bound(slab->holes, freed.offset, {}, &Hole::offset);
  pos = slab->holes.insert(pos, freed);
  if (pos != slab->holes.begin()) {
    auto prev = pos - 1;
    if (prev->offset.Plus(prev->size).value() == pos->offset) {
      prev->size = prev->size.Plus(pos->size).value();
      pos = slab->holes.erase(pos) - 1;
    }
  }
  if (pos + 1 != slab->holes.end()) {
    auto next = pos + 1;
    if (pos->offset.Plus(pos->size).value() == next->offset) {
      pos->size = pos->size.Plus(next->size).value();
      (void)slab->holes.erase(next);
    }
  }

  --slab->live_blocks;
  live_requested_ = live_requested_.Minus(record.requested).value();
  live_allocated_ = live_allocated_.Minus(record.allocated).value();
  hole_bytes_ = hole_bytes_.Plus(record.allocated).value();
  base::Check(blocks_.Erase(id), "erasing known block failed");

  if (slab->live_blocks == 0 && slab->pin_count == 0) {
    const SlabRecord copy = *slab;
    ReleaseSlab(record.slab, copy);
  }
  return {};
}

std::expected<void, SuballocError> ExtentSuballocator::PinSlab(SlabId slab_id) {
  SlabRecord* slab = slabs_.Find(slab_id);
  if (slab == nullptr) {
    return std::unexpected(SuballocError::kUnknownSlab);
  }
  if (slab->pin_count == std::numeric_limits<std::size_t>::max()) {
    return std::unexpected(SuballocError::kOverflow);
  }
  ++slab->pin_count;
  return {};
}

std::expected<void, SuballocError> ExtentSuballocator::UnpinSlab(SlabId slab_id) {
  SlabRecord* slab = slabs_.Find(slab_id);
  if (slab == nullptr) {
    return std::unexpected(SuballocError::kUnknownSlab);
  }
  if (slab->pin_count == 0) {
    return std::unexpected(SuballocError::kInvalid);
  }
  --slab->pin_count;
  if (slab->pin_count == 0 && slab->live_blocks == 0) {
    const SlabRecord copy = *slab;
    ReleaseSlab(slab_id, copy);
  }
  return {};
}

std::expected<void, SuballocError> ExtentSuballocator::SetBudget(Bytes new_budget) {
  if (new_budget < physical_occupied_) {
    return std::unexpected(SuballocError::kDoesNotFit);
  }
  budget_ = new_budget;
  return {};
}

std::optional<Suballocation> ExtentSuballocator::Describe(BlockId id) const {
  const BlockRecord* record = blocks_.Find(id);
  if (record == nullptr) {
    return std::nullopt;
  }
  return Suballocation{
      .id = id,
      .slab = record->slab,
      .offset = record->offset,
      .requested = record->requested,
      .allocated = record->allocated,
  };
}

SuballocatorStats ExtentSuballocator::Stats() const {
  Bytes largest_hole;
  std::size_t pinned_count = 0;
  slabs_.ForEach([&](SlabId /*id*/, const SlabRecord& slab) {
    if (slab.pin_count > 0) {
      ++pinned_count;
    }
    for (const Hole& hole : slab.holes) {
      largest_hole = std::max(largest_hole, hole.size);
    }
  });
  const Bytes unallocated = budget_.Minus(physical_occupied_).value_or(Bytes());
  const Bytes logical_free = unallocated.Plus(hole_bytes_).value_or(Bytes());
  const Bytes padded_tail = live_allocated_.Minus(live_requested_).value_or(Bytes());
  return SuballocatorStats{
      .budget = budget_,
      .extent_size = extent_size_,
      .alignment = alignment_,
      .physical_occupied = physical_occupied_,
      .unallocated_physical = unallocated,
      .live_requested = live_requested_,
      .live_allocated = live_allocated_,
      .padded_tail_bytes = padded_tail,
      .hole_bytes = hole_bytes_,
      .logical_free_bytes = logical_free,
      .largest_contiguous_hole = largest_hole,
      .slab_count = slabs_.size(),
      .pinned_slab_count = pinned_count,
      .live_block_count = blocks_.size(),
  };
}

std::expected<void, std::string> ExtentSuballocator::CheckInvariants() const {
  if (physical_occupied_ > budget_) {
    return std::unexpected(
        std::format("physical_occupied ({}) exceeds budget ({})", physical_occupied_.value(),
                    budget_.value()));
  }
  if (live_requested_ > live_allocated_) {
    return std::unexpected(std::format("live_requested ({}) exceeds live_allocated ({})",
                                       live_requested_.value(), live_allocated_.value()));
  }
  const auto sum = live_allocated_.Plus(hole_bytes_);
  if (!sum || *sum != physical_occupied_) {
    return std::unexpected(
        std::format("live_allocated ({}) + hole_bytes ({}) != physical_occupied ({})",
                    live_allocated_.value(), hole_bytes_.value(), physical_occupied_.value()));
  }

  Bytes counted_physical;
  Bytes counted_holes;
  Bytes counted_requested;
  Bytes counted_allocated;
  std::size_t counted_blocks = 0;
  std::string violation;

  slabs_.ForEach([&](SlabId slab_id, const SlabRecord& slab) {
    if (!violation.empty()) {
      return;
    }
    if (slab.size == Bytes() || slab.size.value() % extent_size_.value() != 0) {
      violation = std::format("slab {} has non-extent size {}", slab_id.ToString(),
                              slab.size.value());
      return;
    }
    if (slab.live_blocks == 0 && slab.pin_count == 0) {
      violation = std::format("unpinned empty slab {} was not reclaimed", slab_id.ToString());
      return;
    }
    counted_physical = counted_physical.Plus(slab.size).value();

    // Collect every range (live blocks + holes) in this slab and verify exact
    // non-overlapping partition of [0, slab.size).
    struct Span {
      Bytes offset;
      Bytes size;
      bool is_hole = false;
    };
    std::vector<Span> spans;
    std::size_t live_in_slab = 0;
    for (std::size_t i = 0; i < slab.holes.size(); ++i) {
      const Hole& hole = slab.holes[i];
      if (hole.size == Bytes() || hole.offset.value() % alignment_.value() != 0 ||
          hole.size.value() % alignment_.value() != 0) {
        violation = std::format("slab {} has malformed hole at {} size {}", slab_id.ToString(),
                                hole.offset.value(), hole.size.value());
        return;
      }
      if (i > 0) {
        const auto prev_end = slab.holes[i - 1].offset.Plus(slab.holes[i - 1].size);
        if (!prev_end || *prev_end >= hole.offset) {
          violation = std::format("slab {} has uncoalesced or overlapping holes at {}",
                                  slab_id.ToString(), hole.offset.value());
          return;
        }
      }
      counted_holes = counted_holes.Plus(hole.size).value();
      spans.push_back(Span{.offset = hole.offset, .size = hole.size, .is_hole = true});
    }
    blocks_.ForEach([&](BlockId block_id, const BlockRecord& block) {
      if (!violation.empty() || block.slab != slab_id) {
        return;
      }
      const std::optional<Bytes> expected_alloc = AlignUp(block.requested);
      if (block.requested == Bytes() || !expected_alloc || block.allocated != *expected_alloc ||
          block.offset.value() % alignment_.value() != 0) {
        violation = std::format("block {} in slab {} has invalid size/alignment",
                                block_id.ToString(), slab_id.ToString());
        return;
      }
      ++live_in_slab;
      ++counted_blocks;
      counted_requested = counted_requested.Plus(block.requested).value();
      counted_allocated = counted_allocated.Plus(block.allocated).value();
      spans.push_back(Span{.offset = block.offset, .size = block.allocated, .is_hole = false});
    });
    if (!violation.empty()) {
      return;
    }
    if (live_in_slab != slab.live_blocks) {
      violation = std::format("slab {} live_blocks ({}) != actual ({})", slab_id.ToString(),
                              slab.live_blocks, live_in_slab);
      return;
    }
    std::ranges::sort(spans, {}, &Span::offset);
    Bytes cursor;
    for (const Span& span : spans) {
      if (span.offset != cursor) {
        violation = std::format("slab {} partition gap/overlap at {} (expected {})",
                                slab_id.ToString(), span.offset.value(), cursor.value());
        return;
      }
      cursor = cursor.Plus(span.size).value();
    }
    if (cursor != slab.size) {
      violation = std::format("slab {} partition ended at {} (expected {})", slab_id.ToString(),
                              cursor.value(), slab.size.value());
      return;
    }
  });
  if (!violation.empty()) {
    return std::unexpected(violation);
  }
  if (counted_blocks != blocks_.size() || counted_physical != physical_occupied_ ||
      counted_holes != hole_bytes_ || counted_requested != live_requested_ ||
      counted_allocated != live_allocated_) {
    return std::unexpected("suballocator summary totals disagree with slab/block contents");
  }
  return {};
}

}  // namespace llmp::memory
