// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "engine/paged_weights.h"

#include <algorithm>
#include <cstddef>
#include <expected>
#include <format>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>

#include "artifact/error.h"
#include "artifact/layout.h"
#include "engine/band_page.h"
#include "engine/support.h"
#include "platform/direct_io.h"

namespace llmp::engine {

namespace {

namespace sc = llmp::scheduler;
using base::Bytes;
using catalog::ExtentId;
using catalog::MemoryClass;
using catalog::Recovery;
using support::Error;
using support::Round;

constexpr std::uint64_t kExtent = kPagedExtent;
constexpr std::uint64_t kFileAlignment = 4096;

WeightGroupKey GroupKeyFor(const artifact::Group& group) {
  switch (group.kind) {
    case artifact::GroupKind::kTable:
    case artifact::GroupKind::kGlobal:
      return {.phase = WeightGroupKey::Phase::kPrelude, .layer = 0};
    case artifact::GroupKind::kLayer:
    case artifact::GroupKind::kExpert:
      return {.phase = WeightGroupKey::Phase::kLayer, .layer = group.layer.value_or(0)};
    case artifact::GroupKind::kHead:
      return {.phase = WeightGroupKey::Phase::kHead, .layer = 0};
  }
  return {.phase = WeightGroupKey::Phase::kPrelude, .layer = 0};
}

}  // namespace

// ------------------------------------------------------------------ slabs

std::expected<SlabLayout, std::string> LayOutSlab(std::span<const std::uint32_t> shard,
                                                  std::span<const std::uint64_t> file,
                                                  std::span<const std::uint64_t> stored,
                                                  std::span<const std::uint64_t> strides,
                                                  std::uint64_t alignment) {
  const std::size_t n = file.size();
  if (n == 0 || shard.size() != n || stored.size() != n || strides.size() != n) {
    return Error("not a slab: empty or mismatched span lengths");
  }
  if (alignment < 16 || alignment > kFileAlignment || (alignment & (alignment - 1)) != 0) {
    return Error("a slab's alignment is a power of two from 16 to 4,096");
  }
  for (std::size_t e = 0; e < n; ++e) {
    if (stored[e] == 0 || strides[e] < stored[e] || stored[e] % kFileAlignment != 0 ||
        strides[e] % 16 != 0) {
      return Error(std::format("expert {} has invalid stored ({}) or stride ({}) bytes", e,
                               stored[e], strides[e]));
    }
  }
  // Consecutive in the file within a shard, try to align the first shard boundary.
  std::optional<std::size_t> change;
  for (std::size_t e = 1; e < n; ++e) {
    if (shard[e] == shard[e - 1]) {
      if (file[e] != file[e - 1] + stored[e - 1]) {
        return Error(
            std::format("expert {}'s group does not follow expert {}'s in the file", e, e - 1));
      }
    } else if (!change) {
      change = e;
    }
  }
  // Prefix sums of strides (before delta).
  std::vector<std::uint64_t> rel(n, 0);
  bool uniform = true;
  for (std::size_t e = 1; e < n; ++e) {
    if (strides[e] != strides[0]) uniform = false;
    if (__builtin_add_overflow(rel[e - 1], strides[e - 1], &rel[e])) {
      return Error("slab virtual offset overflow");
    }
  }
  SlabLayout out;
  out.stride = uniform ? strides[0] : 0;
  if (change) {
    // A page boundary in the gap before the group that starts the second
    // shard: δ ≡ -rel[change] (mod 2 MiB), rounded up to alignment within gap.
    const std::uint64_t gap = strides[*change - 1] - stored[*change - 1];
    const std::uint64_t at = rel[*change] % kExtent;
    const std::uint64_t r = (kExtent - at) % kExtent;
    const std::uint64_t delta = Round(r, alignment);
    if (delta - r <= gap) out.delta = delta % kExtent;
  }
  out.offsets.resize(n);
  for (std::size_t e = 0; e < n; ++e) {
    if (__builtin_add_overflow(out.delta, rel[e], &out.offsets[e])) {
      return Error("slab offset overflow");
    }
  }
  std::uint64_t end = 0;
  if (__builtin_add_overflow(out.offsets[n - 1], stored[n - 1], &end)) {
    return Error("slab end overflow");
  }
  const std::uint64_t pages = (end / kExtent) + ((end % kExtent) != 0 ? 1ULL : 0ULL);
  out.pages.reserve(pages);
  std::size_t cursor = 0;
  for (std::uint64_t p = 0; p < pages; ++p) {
    const std::uint64_t lo = p * kExtent;
    const std::uint64_t hi = lo + kExtent;
    SlabPage result;
    SlabRead page;
    std::uint64_t first = 0;  // the first piece's file position
    std::uint64_t last = 0;   // the last piece's file end
    auto finish = [&]() {
      page.file_offset = first / kFileAlignment * kFileAlignment;
      page.length = Round(last, kFileAlignment) - page.file_offset;
      if (page.length > kSlabSlotBytes) {
        return false;
      }
      for (std::size_t i = 0; i < page.pieces; ++i) {
        page.slot_offset.at(i) -= page.file_offset;
      }

      if (!result.pieces)
        static_cast<SlabRead&>(result) = page;
      else
        result.additional.push_back(page);
      page = {};
      return true;
    };
    while (cursor < n && out.offsets[cursor] + stored[cursor] <= lo) {
      ++cursor;
    }
    for (std::size_t e = cursor; e < n && out.offsets[e] < hi; ++e) {
      const std::uint64_t start = out.offsets[e];
      const std::uint64_t piece_lo = std::max(lo, start);
      const std::uint64_t piece_hi = std::min(hi, start + stored[e]);
      if (piece_lo >= piece_hi) {
        continue;  // the page starts in the gap after this group
      }
      const std::uint64_t position = file[e] + (piece_lo - start);
      const std::uint64_t len = piece_hi - piece_lo;
      if (page.pieces &&
          (shard[e] != page.shard || position != last || page.pieces == kSlabPieces)) {
        if (!finish()) return Error("slab read exceeds landing slot");
      }
      if (!page.pieces) {
        page.shard = shard[e];
        first = position;
      }
      // Coalesce contiguous pieces (when there is no VMM gap between consecutive experts).
      if (page.pieces > 0 &&
          page.page_offset.at(page.pieces - 1) + page.bytes.at(page.pieces - 1) == piece_lo - lo &&
          page.slot_offset.at(page.pieces - 1) + page.bytes.at(page.pieces - 1) == position) {
        page.bytes.at(page.pieces - 1) += len;
        last = position + len;
        continue;
      }
      page.page_offset.at(page.pieces) = piece_lo - lo;
      page.bytes.at(page.pieces) = len;
      page.slot_offset.at(page.pieces) = position;  // made relative below
      ++page.pieces;
      last = position + len;
    }
    if (page.pieces == 0) {
      return Error(std::format("page {} holds no group's bytes", p));
    }
    if (!finish()) return Error("slab read exceeds landing slot");
    out.pages.push_back(std::move(result));
  }
  return out;
}

std::expected<SlabLayout, std::string> LayOutSlab(std::span<const std::uint32_t> shard,
                                                  std::span<const std::uint64_t> file,
                                                  std::uint64_t stored, std::uint64_t stride,
                                                  std::uint64_t alignment) {
  const std::size_t n = file.size();
  if (n == 0 || shard.size() != n || stored == 0 || stride < stored ||
      stored % kFileAlignment != 0) {
    return Error("not a slab: no groups, or a stride below the groups' stored bytes");
  }
  std::vector<std::uint64_t> stored_vec(n, stored);
  std::vector<std::uint64_t> stride_vec(n, stride);
  return LayOutSlab(shard, file, stored_vec, stride_vec, alignment);
}

// ------------------------------------------------------------------ weights

std::array<std::uint8_t, 32> ArtifactKey(const artifact::Artifact& artifact) {
  base::Sha256 hash;
  hash.Update("llmp.weight.v2/")
      .Update(artifact.content_digest())
      .Update(base::ToHex(artifact.index_digest()));
  if (const auto& part = artifact.partition()) {
    hash.Update("/band/").Update(part->assignment_sha256).Update(std::format("/{}", part->rank));
  } else
    hash.Update("/whole");
  return hash.Finish();
}

PagedWeights::Status PagedWeights::Open(const std::filesystem::path& path,
                                        const artifact::OpenOptions& options) {
  checked_places_.reset();
  auto opened = artifact::Artifact::Open(path, options);
  if (!opened) {
    return Error(
        std::format("the artifact {} was refused: {}", path.string(), opened.error().ToString()));
  }
  return Open(std::make_shared<artifact::Artifact>(std::move(*opened)), path);
}

PagedWeights::Status PagedWeights::Open(std::shared_ptr<const artifact::Artifact> artifact,
                                        const std::filesystem::path& label) {
  if (!artifact) return Error("the weights' shared artifact is absent");
  checked_places_.reset();
  artifact_ = std::move(artifact);
  path_ = label;
  // Its shards open only while its model is active (Register).
  // The artifact's identity orders victim ties (catalog.h ContentKey).
  key_ = ArtifactKey(*artifact_);
  return {};
}

PagedWeights::Status PagedWeights::Reserve(PagedNode& node, std::span<const GroupPlace> place,
                                           std::span<const SlabSpec> slabs) {
  checked_places_.reset();
  if (!opened()) {
    return Error("the weights' artifact is not open");
  }
  // It calls the provider from this thread: after Run that is the backing
  // lane's alone (paged_node.h ReserveState).
  if (node.threaded()) return Error("the weights are reserved only before Run");
  const artifact::Artifact& artifact = *artifact_;
  const auto groups = artifact.groups();
  if (place.size() != groups.size()) {
    return Error("a place per group");
  }
  std::string required(artifact.cells().size(), '0');
  if (!required.empty()) {
    for (std::size_t g = 0; g < groups.size(); ++g)
      if (place[g] != GroupPlace::kNone) required[groups[g].shard] = '1';
    for (const auto& slab : slabs) {
      if (std::uint64_t{slab.first_group} + slab.count > groups.size())
        return Error("invalid slab closure");
      for (std::size_t i = 0; i < slab.count; ++i)
        required[groups[slab.first_group + i].shard] = '1';
    }
    for (std::size_t g = 0; g < groups.size(); ++g)
      if (required[groups[g].shard] == '1')
        for (const auto& run : artifact.BandRuns(g)) required[run.shard] = '1';
    if (auto ok = artifact.RequireCells(required); !ok) return Error(ok.error());
  }
  // Each slab's layout, and which slab each of its groups is in.
  std::vector<SlabLayout> layouts(slabs.size());
  std::vector<std::int64_t> slab_of(groups.size(), -1);
  for (std::size_t s = 0; s < slabs.size(); ++s) {
    const SlabSpec& spec = slabs[s];
    if (spec.count == 0 || std::uint64_t{spec.first_group} + spec.count > groups.size()) {
      return Error(std::format("slab {} names groups the artifact does not have", s));
    }
    const bool variable = !spec.strides.empty();
    if (variable && spec.strides.size() != spec.count) {
      return Error(std::format("slab {} variable strides length does not match count", s));
    }
    const std::uint64_t stored0 = groups[spec.first_group].stored.value();
    const auto slab_layer = groups[spec.first_group].layer;
    std::vector<std::uint32_t> shard(spec.count);
    std::vector<std::uint64_t> file(spec.count);
    std::vector<std::uint64_t> stored(spec.count);
    for (std::uint32_t e = 0; e < spec.count; ++e) {
      const std::uint32_t g = spec.first_group + e;
      if (groups[g].kind != artifact::GroupKind::kExpert ||
          (!variable && groups[g].stored.value() != stored0) || groups[g].layer != slab_layer ||
          place[g] != GroupPlace::kNone || slab_of[g] >= 0) {
        return Error(std::format("slab {}'s expert groups are not valid for this slab spec", s));
      }
      const auto range = artifact::ChunkRangeOf(artifact.layout(), {.group = g, .chunk = 0});
      if (!range) {
        return Error("an expert group's file range");
      }
      shard[e] = range->shard;
      file[e] = range->file_offset.value();
      stored[e] = groups[g].stored.value();
      slab_of[g] = static_cast<std::int64_t>(s);
    }
    auto layout = variable ? LayOutSlab(shard, file, stored, spec.strides, spec.alignment)
                           : LayOutSlab(shard, file, stored0, spec.stride, spec.alignment);
    if (!layout) {
      return Error(std::format("slab {}: {}", s, layout.error()));
    }
    layouts[s] = std::move(*layout);
    for (std::uint32_t e = 0; e < spec.count; ++e) {
      const std::uint64_t stride_e = variable ? spec.strides[e] : spec.stride;
      slab_padding_ += (stride_e - stored[e]);
    }
  }
  for (std::size_t g = 0; g < groups.size(); ++g) {
    if (place[g] != GroupPlace::kNone && groups[g].kind == artifact::GroupKind::kExpert) {
      return Error(std::format("expert group {} is placed as a dense group", g));
    }
  }
  // Places, in file order: dense regions and slabs in the device
  // reservation, host groups in the host one.
  std::vector<std::uint32_t> order(groups.size());
  std::ranges::iota(order, 0U);
  std::ranges::sort(order, [&](std::uint32_t a, std::uint32_t b) {
    return std::pair(groups[a].shard, groups[a].offset.value()) <
           std::pair(groups[b].shard, groups[b].offset.value());
  });
  std::vector<std::uint64_t> region(groups.size(), 0);
  std::vector<std::uint64_t> slab_region(slabs.size(), 0);
  std::vector<bool> slab_placed(slabs.size(), false);
  for (const std::uint32_t g : order) {
    if (slab_of[g] >= 0) {
      const auto s = static_cast<std::size_t>(slab_of[g]);
      if (!slab_placed[s]) {
        slab_placed[s] = true;
        slab_region[s] = bytes_;
        bytes_ += layouts[s].bytes();
      }
    } else if (place[g] == GroupPlace::kDevice) {
      region[g] = bytes_;
      bytes_ += std::uint64_t{groups[g].chunks} * kExtent;
    } else if (place[g] == GroupPlace::kHost) {
      region[g] = host_bytes_;
      host_bytes_ += std::uint64_t{groups[g].chunks} * kExtent;
    }
  }
  auto& memory = node.memory();
  auto reservation = memory.Reserve(Bytes(std::max<std::uint64_t>(bytes_, kExtent)));
  if (!reservation) {
    return Error(std::format("reserving the weights: {}", reservation.error().detail));
  }
  reservation_ = *reservation;
  const std::uint64_t base = memory.RangeOf(reservation_).value().base;
  std::uint64_t host_base = 0;
  if (host_bytes_ != 0) {
    auto host = memory.Reserve(Bytes(host_bytes_));
    if (!host) {
      return Error(std::format("reserving the weights' host groups: {}", host.error().detail));
    }
    host_reservation_ = *host;
    host_base = memory.RangeOf(host_reservation_).value().base;
  }
  group_address_.assign(groups.size(), 0);
  for (std::uint32_t g = 0; g < groups.size(); ++g) {
    if (slab_of[g] >= 0) {
      const auto s = static_cast<std::size_t>(slab_of[g]);
      const std::uint32_t e = g - slabs[s].first_group;
      group_address_[g] = base + slab_region[s] + layouts[s].offsets[e];
    } else if (place[g] == GroupPlace::kDevice) {
      group_address_[g] = base + region[g];
    } else if (place[g] == GroupPlace::kHost) {
      group_address_[g] = host_base + region[g];
    }
  }

  const auto add = [&](catalog::ContentKey content) -> std::expected<ExtentId, std::string> {
    auto extent = node.catalog().AddExtent({.domain = node.domain(),
                                            .memory_class = MemoryClass::kWeights,
                                            .recovery = Recovery::kFromArtifact,
                                            .size = Bytes(kExtent),
                                            .content = content});
    if (!extent) {
      return Error("cataloging a weight extent");
    }
    return *extent;
  };
  std::ranges::fill(slab_placed, false);
  for (const std::uint32_t g : order) {
    if (slab_of[g] >= 0) {
      const auto s = static_cast<std::size_t>(slab_of[g]);
      if (slab_placed[s]) {
        continue;
      }
      slab_placed[s] = true;
      const SlabLayout& slab = layouts[s];
      for (std::uint32_t p = 0; p < slab.pages.size(); ++p) {
        const SlabPage& page = slab.pages[p];
        auto extent = add({.artifact = key_, .group = slabs[s].first_group, .chunk = p});
        if (!extent) {
          return std::unexpected(extent.error());
        }
        const std::uint64_t offset = slab_region[s] + (std::uint64_t{p} * kExtent);
        sc::PageSource source{.read = {.fd = -1,
                                       .offset = page.file_offset,
                                       .memory = nullptr,
                                       .length = page.length},
                              .landed = true,
                              .destination = 0,
                              .pieces = {},
                              .piece_count = page.pieces,
                              .backing = sc::BackingPlace{.reservation = reservation_,
                                                          .offset = Bytes(offset),
                                                          .size = Bytes(kExtent),
                                                          .allocation_class = node.device_class()}};
        for (std::size_t i = 0; i < page.pieces; ++i) {
          source.pieces.at(i) =
              sc::LandedPiece{.slot_offset = page.slot_offset.at(i),
                              .destination = base + offset + page.page_offset.at(i),
                              .length = Bytes(page.bytes.at(i))};
        }
        std::vector<std::uint32_t> shards;
        auto primary = page.shard;
        if (!artifact.BandRuns(slabs[s].first_group).empty()) {
          BandPage band;
          auto lo = std::uint64_t{p} * kExtent;
          auto e = std::ranges::upper_bound(slab.offsets, lo);
          if (e != slab.offsets.begin()) --e;
          for (; e != slab.offsets.end() && *e < lo + kExtent; ++e) {
            auto id = slabs[s].first_group + static_cast<std::uint32_t>(e - slab.offsets.begin());
            band.Append(artifact.BandRuns(id), base + slab_region[s] + *e, base + offset);
          }
          if (!band.Seal(source, primary, shards)) return Error("empty banded slab page");
          read_bytes_ += band.transferred;
        } else if (!page.additional.empty()) {
          auto extra = std::make_shared<std::vector<sc::LandedRead>>();
          for (const auto& part : page.additional) {
            auto& read = extra->emplace_back();
            read.read = {
                .fd = -1, .offset = part.file_offset, .memory = nullptr, .length = part.length};
            read.piece_count = part.pieces;
            for (std::size_t i = 0; i < part.pieces; ++i)
              read.pieces.at(i) = {.slot_offset = part.slot_offset.at(i),
                                   .destination = base + offset + part.page_offset.at(i),
                                   .length = Bytes(part.bytes.at(i))};
            shards.push_back(part.shard);
            read_bytes_ += part.length;
          }
          source.additional = std::move(extra);
        }
        if (artifact.BandRuns(slabs[s].first_group).empty()) read_bytes_ += page.length;
        extents_.push_back(*extent);
        sources_.push_back({.address = base + offset,
                            .group = slabs[s].first_group,
                            .shard = primary,
                            .additional_shards = std::move(shards),
                            .host = false,
                            .group_key = GroupKeyFor(groups[slabs[s].first_group]),
                            .source = source});
      }
      continue;
    }
    if (place[g] == GroupPlace::kNone) {
      continue;
    }
    const bool host = place[g] == GroupPlace::kHost;
    for (std::uint32_t c = 0; c < groups[g].chunks; ++c) {
      const auto range = artifact::ChunkRangeOf(artifact.layout(), {.group = g, .chunk = c});
      if (!range) {
        return Error("a chunk's range");
      }
      auto extent = add({.artifact = key_, .group = g, .chunk = c});
      if (!extent) {
        return std::unexpected(extent.error());
      }
      const std::uint64_t offset = region[g] + (std::uint64_t{c} * kExtent);
      const std::uint64_t address = (host ? host_base : base) + offset;
      sc::PageSource source{
          .read = {.fd = -1,
                   .offset = range->file_offset.value(),
                   // A host group's chunk in place, into host VMM the CPU
                   // maps (D-034).
                   // NOLINTNEXTLINE(performance-no-int-to-ptr)
                   .memory = host ? reinterpret_cast<std::byte*>(address) : nullptr,
                   .length = range->length.value()},
          .landed = !host,
          .destination = host ? 0 : address,
          .backing =
              sc::BackingPlace{.reservation = host ? host_reservation_ : reservation_,
                               .offset = Bytes(offset),
                               .size = Bytes(kExtent),
                               .allocation_class = host ? node.host_class() : node.device_class()}};
      auto primary = range->shard;
      std::vector<std::uint32_t> extra;
      if (auto runs = artifact.BandRuns(g); !runs.empty()) {
        if (host) return Error("banded group needs device landing");
        BandPage band;
        band.Append(runs, base + region[g], address);
        if (!band.Seal(source, primary, extra)) return Error("empty banded page");
        read_bytes_ += band.transferred;
      } else
        read_bytes_ += range->length.value();
      extents_.push_back(*extent);
      sources_.push_back({.address = address,
                          .group = g,
                          .shard = primary,
                          .additional_shards = std::move(extra),
                          .host = host,
                          .group_key = GroupKeyFor(groups[g]),
                          .source = source});
    }
  }
  return {};
}

PagedWeights::Status PagedWeights::Register(PagedNode& node, int owner) {
  checked_places_.reset();
  // Each shard a weight file of the owner's, read by identity: open only
  // while the model is active (paged_node.h), and checked each time it
  // opens against the size its installed manifest lists. Weights with no
  // artifact (an empty component) register nothing.
  node_ = &node;
  files_.clear();
  const std::size_t shards = opened() ? artifact_->shards().size() : 0;
  for (std::uint32_t s = 0; s < shards; ++s) {
    if (!artifact_->Covered(s) || !artifact_->Selected(s)) {
      files_.emplace_back();
      continue;
    }
    auto file = node.AddWeightFile(
        owner, [weights = artifact_, s, path = path_]() -> std::expected<int, std::string> {
          auto fd = weights->OpenShardForDirectRead(s);
          if (!fd) {
            const auto& shard = weights->shards()[s];
            return std::unexpected(std::format(
                "shard {} ({}) of the artifact {} cannot be opened for direct reads: {}{}", s,
                shard.path, path.string(), fd.error().ToString(),
                fd.error().rule == artifact::Rule::kFileSize
                    ? std::format(" (its installed manifest lists {} bytes)",
                                  shard.data_offset.value() + shard.data_bytes.value())
                    : std::string()));
          }
          // Direct reads bypass the page cache. Release clean import/validation
          // pages once at shard open, before VMM growth competes for RAM (RE-057).
          platform::ReleaseCachedPages(fd->get());
          return fd->release();
        });
    if (!file) {
      return Error(file.error());
    }
    files_.push_back(*file);
  }
  if (auto registered = node.WithScheduler(
          [&]() -> Status {
            for (std::size_t i = 0; i < extents_.size(); ++i) {
              sources_[i].source.file = files_.at(sources_[i].shard);
              if (auto& source = sources_[i]; source.source.additional) {
                auto reads =
                    std::make_shared<std::vector<sc::LandedRead>>(*source.source.additional);
                for (std::size_t j = 0; j < reads->size(); ++j)
                  reads->at(j).file = files_.at(source.additional_shards.at(j));
                source.source.additional = std::move(reads);
              }
              auto set = node.scheduler().SetSource(extents_[i], sources_[i].source);
              if (!set) {
                return Error(std::format("a weight's source: {}", sc::ToString(set.error())));
              }
            }
            return {};
          },
          "registering weight places");
      !registered) {
    return registered;
  }
  for (std::size_t i = 0; i < extents_.size(); ++i) {
    node.AddSpan({.base = sources_[i].address,
                  .size = kExtent,
                  .extent = extents_[i],
                  .memory_class = MemoryClass::kWeights,
                  .device = !sources_[i].host,
                  .owner = owner});
  }
  return {};
}

void PagedWeights::CheckPlaces(const sc::Scheduler& scheduler, PlaceCheck& check) const {
  (void)CheckPlacesImpl(scheduler, check);
}

void PagedWeights::CheckGroupPlaces(const sc::Scheduler& scheduler,
                                    std::span<const ExtentId> subset, PlaceCheck& check) const {
  if (subset.empty()) return;
  // Sorted once: a group per layer as each lands would otherwise cost
  // extents x subset per group.
  std::vector<ExtentId> sorted(subset.begin(), subset.end());
  std::ranges::sort(sorted);
  for (std::size_t i = 0; i < extents_.size() && i < sources_.size(); ++i) {
    if (std::ranges::binary_search(sorted, extents_[i])) {
      check.Check(scheduler, extents_[i], sources_[i].source);
    }
  }
}

bool PagedWeights::CheckPlacesImpl(const sc::Scheduler& scheduler, PlaceCheck& check) const {
  const auto stamp = scheduler.placement_stamp();
  if (stamp.cacheable() && checked_places_ == stamp) return true;
  checked_places_.reset();
  const auto before = check.moved;
  for (std::size_t i = 0; i < extents_.size() && i < sources_.size(); ++i) {
    check.Check(scheduler, extents_[i], sources_[i].source);
  }
  if (stamp.cacheable() && extents_.size() == sources_.size() && check.moved == before) {
    checked_places_ = stamp;
  }
  return false;
}

std::uint64_t PagedWeights::resource_address(std::uint32_t resource) const {
  const auto& r = artifact_->resources()[resource];
  if (r.is_external()) return 0;
  return group_address_.at(r.group) + r.offset.value();
}

std::uint64_t PagedWeights::array_address(std::uint32_t array) const {
  const auto& a = artifact_->expert_arrays()[array];
  return group_address_.at(a.first_group) + a.slice_offset(0).value();
}

std::vector<ExtentId> PagedWeights::ExtentsWhere(
    const std::function<bool(std::uint32_t group, bool host)>& which) const {
  std::vector<ExtentId> out;
  for (std::size_t i = 0; i < extents_.size() && i < sources_.size(); ++i) {
    if (which(sources_[i].group, sources_[i].host)) {
      out.push_back(extents_[i]);
    }
  }
  return out;
}

std::optional<WeightGroupKey> PagedWeights::GroupOf(ExtentId extent) const {
  for (std::size_t i = 0; i < extents_.size() && i < sources_.size(); ++i) {
    if (extents_[i] == extent) {
      return sources_[i].group_key;
    }
  }
  return std::nullopt;
}

std::vector<WeightExtentGroup> PagedWeights::LayerGroups() const {
  std::map<WeightGroupKey, std::vector<ExtentId>> grouped;
  for (std::size_t i = 0; i < extents_.size() && i < sources_.size(); ++i) {
    grouped[sources_[i].group_key].push_back(extents_[i]);
  }
  std::vector<WeightExtentGroup> out;
  out.reserve(grouped.size());
  for (auto& [key, extents] : grouped) {
    out.push_back(WeightExtentGroup{.key = key, .extents = std::move(extents)});
  }
  return out;
}

bool PagedWeights::Contains(std::uint64_t address, std::uint64_t bytes) const {
  std::uint64_t end = 0;
  if (address == 0 || bytes == 0 || __builtin_add_overflow(address, bytes, &end)) return false;
  return std::ranges::any_of(sources_, [&](const Source& source) {
    return !source.host && source.address != 0 && source.address < end &&
           address < source.address + kExtent;
  });
}

std::expected<std::size_t, std::string> PagedWeights::ExtentsTouching(
    std::uint64_t address, std::uint64_t bytes, std::span<catalog::ExtentId> destination) const {
  std::uint64_t end = 0;
  if (address == 0 || bytes == 0 || __builtin_add_overflow(address, bytes, &end) ||
      sources_.size() != extents_.size())
    return Error("a weight interval is empty or overflows");
  // Successful no-host Reserve appends every device page in reservation
  // order. Derive ordinals from that existing geometry, never from ExtentIds.
  // Release/retry/partial Reserve can leave old arrays: require the complete
  // current reservation and each touched page, otherwise use the original scan.
  std::uint64_t complete_bytes = 0;
  std::uint64_t range_end = 0;
  if (reservation_.valid() && host_bytes_ == 0 && !sources_.empty() && bytes_ != 0 &&
      !__builtin_mul_overflow(static_cast<std::uint64_t>(sources_.size()), kExtent,
                              &complete_bytes) &&
      complete_bytes == bytes_ &&
      !__builtin_add_overflow(sources_.front().address, bytes_, &range_end)) {
    const auto base = sources_.front().address;
    const auto current = [&](std::size_t index) {
      const auto& source = sources_[index];
      const auto& backing = source.source.backing;
      const auto offset = static_cast<std::uint64_t>(index) * kExtent;
      return !source.host && source.address == base + offset && backing &&
             backing->reservation == reservation_ && backing->offset.value() == offset &&
             backing->size.value() == kExtent;
    };
    if (base != 0 && current(0) && current(sources_.size() - 1) && address >= base &&
        end <= range_end) {
      const auto first = static_cast<std::size_t>((address - base) / kExtent);
      const auto last = static_cast<std::size_t>((end - 1 - base) / kExtent);
      const auto count = last - first + 1;
      if (last < sources_.size() && count <= destination.size()) {
        bool valid = true;
        for (std::size_t i = first; i <= last; ++i) {
          if (!current(i)) {
            valid = false;
            break;
          }
        }
        if (valid) {
          for (std::size_t i = 0; i < count; ++i) destination[i] = extents_[first + i];
          return count;
        }
      }
    }
  }
  // Pages are disjoint by Reserve. Count their exact intersection; no hole in
  // an unplaced group or a host reservation may be treated as a device page.
  std::uint64_t covered = 0;
  std::size_t count = 0;
  for (const Source& source : sources_) {
    if (source.host) continue;
    std::uint64_t page_end = 0;
    if (__builtin_add_overflow(source.address, kExtent, &page_end))
      return Error("a reserved weight page overflows");
    const auto lo = std::max(address, source.address);
    const auto hi = std::min(end, page_end);
    if (lo >= hi) continue;
    if (__builtin_add_overflow(covered, hi - lo, &covered))
      return Error("a weight interval coverage overflows");
    ++count;
  }
  if (covered != bytes || count > destination.size())
    return Error("a weight interval is not completely placed or its output is too small");
  std::size_t next = 0;
  for (std::size_t i = 0; i < sources_.size(); ++i) {
    const Source& source = sources_[i];
    if (!source.host && source.address < end && address < source.address + kExtent)
      destination[next++] = extents_[i];
  }
  return next;
}

std::vector<PagedWeights::Range> PagedWeights::Unwritten() const {
  std::vector<Range> out;
  for (const Source& s : sources_) {
    if (s.host) {
      continue;
    }
    const std::uint64_t start = s.address;
    const std::uint64_t end = start + kExtent;
    if (s.source.piece_count == 0) {
      const std::uint64_t written = s.source.destination + s.source.read.length;
      if (written < end) {
        out.push_back({.address = written, .bytes = end - written, .slab = false});
      }
      continue;
    }
    // Compact bands alternate destination rows. Reads are in file order,
    // so collect and merge the actual byte ranges before finding holes.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> writes;
    std::uint64_t at = start;
    auto visit = [&](const auto& read) {
      for (std::size_t i = 0; i < read.piece_count; ++i) {
        const sc::LandedPiece& piece = read.pieces.at(i);
        const auto width = piece.width ? piece.width : piece.length.value();
        for (std::uint64_t row = 0; row < (piece.height ? piece.height : 1); ++row) {
          auto dest = piece.destination + row * piece.dst_pitch;
          writes.emplace_back(dest, dest + width);
        }
      }
    };
    visit(s.source);
    if (s.source.additional)
      for (const auto& r : *s.source.additional) visit(r);
    std::ranges::sort(writes);
    for (auto [lo, hi] : writes) {
      if (lo > at) out.push_back({.address = at, .bytes = lo - at, .slab = true});
      at = std::max(at, hi);
    }
    if (at < end) {
      out.push_back({.address = at, .bytes = end - at, .slab = true});
    }
  }
  return out;
}

PagedWeights::Status PagedWeights::Release(providers::VmmProvider& memory) {
  checked_places_.reset();
  std::vector<std::string> problems;
  for (providers::ReservationId* reservation : {&reservation_, &host_reservation_}) {
    if (reservation->valid() && !memory.Free(*reservation)) {
      problems.emplace_back("a weights reservation still has mappings");
      continue;
    }
    *reservation = {};
  }
  return support::Joined(problems);
}

}  // namespace llmp::engine
