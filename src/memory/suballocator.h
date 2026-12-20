// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Hole-aware state-block suballocator over whole physical extents (D-050;
// docs/reservation-policy.md#worked-cases-and-implementation-gates):
// physical backing is acquired and released only in whole extents of
// `extent_size`, while state blocks are suballocated inside resident slabs
// at `alignment` granularity (accounting for padded tails).
//
// Free holes inside partially-occupied or pinned slabs are tracked as
// logical free space (`hole_bytes`, `logical_free_bytes`), NEVER as
// stitchable physical capacity: a request of size S fits only if a single
// slab holds a contiguous free hole >= AlignUp(S) or `unallocated_physical`
// can supply the whole physical extent(s) required. Logical free bytes
// scattered across suballocation holes never authorize an impossible
// physical allocation.
//
// Vendor-free and host-only: part of `llmp_memory`.

#ifndef LLMP_MEMORY_SUBALLOCATOR_H_
#define LLMP_MEMORY_SUBALLOCATOR_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <vector>

#include "base/bytes.h"
#include "base/ids.h"

namespace llmp::memory {

using base::Bytes;

struct SuballocBlockTag {
  static constexpr const char* kName = "suballoc_block";
};
struct SuballocSlabTag {
  static constexpr const char* kName = "suballoc_slab";
};
using BlockId = base::Id<SuballocBlockTag>;
using SlabId = base::Id<SuballocSlabTag>;

enum class SuballocError : std::uint8_t {
  kInvalid,       // zero size or invalid configuration
  kOverflow,      // checked arithmetic overflow
  kOutOfMemory,   // no contiguous hole or whole physical extent fits
  kUnknownBlock,  // stale or unknown block identity
  kUnknownSlab,   // stale or unknown slab identity
  kDoesNotFit,    // budget reduction below physical_occupied
  kExhausted,     // slot table exhausted
};

std::string ToString(SuballocError error);

struct Suballocation {
  BlockId id;
  SlabId slab;
  Bytes offset;
  Bytes requested;
  Bytes allocated;  // rounded up to alignment (includes padded tail)
};

struct SuballocatorStats {
  Bytes budget;
  Bytes extent_size;
  Bytes alignment;
  Bytes physical_occupied;     // active slabs' whole physical backing
  Bytes unallocated_physical;  // budget - physical_occupied
  Bytes live_requested;        // sum of live blocks' requested bytes
  Bytes live_allocated;        // sum of live blocks' aligned bytes
  Bytes padded_tail_bytes;     // live_allocated - live_requested
  Bytes hole_bytes;            // free holes inside occupied/pinned slabs
  // Naive logical free bytes (unallocated_physical + hole_bytes). Exposed
  // for diagnostics and to prove admission never relies on it.
  Bytes logical_free_bytes;
  Bytes largest_contiguous_hole;  // largest single free hole inside one slab
  std::size_t slab_count = 0;
  std::size_t pinned_slab_count = 0;
  std::size_t live_block_count = 0;
};

class ExtentSuballocator {
 public:
  // `extent_size` and `alignment` must be non-zero, and `extent_size` must
  // be a multiple of `alignment`.
  ExtentSuballocator(Bytes extent_size, Bytes alignment, Bytes budget);

  // Pure admission checks: never sum fragmented holes across slabs.
  bool CanFit(Bytes size) const;
  // Whether `count` brand-new whole physical extents fit in
  // `unallocated_physical`, ignoring all suballocation holes.
  bool CanFitPhysicalExtents(std::size_t count) const;

  std::expected<Suballocation, SuballocError> Allocate(Bytes size);
  std::expected<void, SuballocError> Free(BlockId id);

  // Pinning a slab (e.g. persistent registration) is reference-counted and
  // keeps its physical backing occupied and non-reclaimable even when all
  // blocks inside it are freed. Unpinning an empty slab releases its physical
  // backing immediately once its pin count reaches zero; unpinning an unpinned
  // slab returns SuballocError::kInvalid.
  std::expected<void, SuballocError> PinSlab(SlabId slab);
  std::expected<void, SuballocError> UnpinSlab(SlabId slab);

  // D-050: never shrink the accounting budget below physical_occupied.
  std::expected<void, SuballocError> SetBudget(Bytes new_budget);

  std::optional<Suballocation> Describe(BlockId id) const;
  SuballocatorStats Stats() const;

  // Read-only invariant audit: checks physical_occupied <= budget, exact
  // partition of every slab into live blocks and coalesced free holes,
  // accounting totals, and that no unpinned empty slab remains occupied.
  std::expected<void, std::string> CheckInvariants() const;

 private:
  struct Hole {
    Bytes offset;
    Bytes size;
  };
  struct SlabRecord {
    Bytes size;               // multiple of extent_size_
    std::vector<Hole> holes;  // sorted by offset, non-overlapping, coalesced
    std::size_t live_blocks = 0;
    std::size_t pin_count = 0;
  };
  struct BlockRecord {
    SlabId slab;
    Bytes offset;
    Bytes requested;
    Bytes allocated;
  };

  std::optional<Bytes> AlignUp(Bytes size) const;
  std::optional<Bytes> PhysicalSpanFor(Bytes aligned) const;
  void ReleaseSlab(SlabId slab_id, const SlabRecord& slab);

  Bytes extent_size_;
  Bytes alignment_;
  Bytes budget_;
  Bytes physical_occupied_;
  Bytes live_requested_;
  Bytes live_allocated_;
  Bytes hole_bytes_;
  base::SlotTable<SuballocSlabTag, SlabRecord> slabs_;
  base::SlotTable<SuballocBlockTag, BlockRecord> blocks_;
};

}  // namespace llmp::memory

#endif  // LLMP_MEMORY_SUBALLOCATOR_H_
