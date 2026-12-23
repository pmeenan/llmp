// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "import/indexed_parts.h"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <numeric>
#include <tuple>
#include <utility>

#include "format/encoding.h"

namespace llmp::import {
namespace {
Error Bad(std::string_view why, Rule rule = Rule::kContainer) {
  return {.rule = rule, .reason = why};
}
bool Add(std::uint64_t& a, std::uint64_t b) {
  if (b > std::numeric_limits<std::uint64_t>::max() - a) return false;
  a += b;
  return true;
}
bool IsFoldSourceEncoding(format::Encoding e) {
  return e == format::Encoding::kF32 || e == format::Encoding::kF16 || e == format::Encoding::kBF16;
}
// `a` a source's format (as the output would read it), `b` the output's.
// An NVFP4 output's fp4_inputs is the checkpoint's W4A4 declaration
// (normalize.cc, from its `input_scale` tensors), recorded on the output
// only: its sources' formats never carry it.
bool SameEncoding(const format::TensorFormat& a, const format::TensorFormat& b) {
  auto params = a.params;
  if (a.encoding == format::Encoding::kNvfp4 && !params.fp4_inputs)
    params.fp4_inputs = b.params.fp4_inputs;
  return a.encoding == b.encoding && params == b.params && a.layout == b.layout &&
         a.stacked == b.stacked;
}
bool DenseReshape(const format::TensorFormat& a, const format::TensorFormat& b) {
  if (!SameEncoding(a, b)) return false;
  // A two-dimensional scale grid binds to the logical row and column axes.
  // Moving a singleton across those axes can change scale boundaries even
  // when both physical parts keep exactly the same byte counts.
  if (a.encoding == format::Encoding::kFp8Scaled) return a.shape.ne == b.shape.ne;
  const bool ok_dense =
      a.layout == format::Layout::kDense &&
      (a.encoding == format::Encoding::kBF16 || a.encoding == format::Encoding::kF32 ||
       a.encoding == format::Encoding::kF16);
  const bool ok_split =
      a.layout == format::Layout::kSplit &&
      (a.encoding == format::Encoding::kAffine || a.encoding == format::Encoding::kMxfp8 ||
       a.encoding == format::Encoding::kMxfp4 || a.encoding == format::Encoding::kNvfp4);
  if (!ok_dense && !ok_split) return false;
  // A role-declared 2D -> 1D dense flatten (e.g. Mamba2 ssm_norm [d, g] -> [d*g])
  // keeps contiguous element order and byte layout without permitting 2D reshapes.
  if (ok_dense && a.shape.rank == 2 && b.shape.rank == 1 && a.shape.ne[2] == 1 &&
      a.shape.ne[3] == 1 && b.shape.ne[1] == 1 && b.shape.ne[2] == 1 && b.shape.ne[3] == 1) {
    std::uint64_t flat = 0;
    if (!__builtin_mul_overflow(a.shape.ne[0], a.shape.ne[1], &flat) && flat > 0 &&
        flat == b.shape.ne[0])
      return true;
  }
  // Only remove/insert singleton axes, retaining the order of actual axes.
  std::array<std::uint64_t, 4> left{};
  std::array<std::uint64_t, 4> right{};
  std::size_t x = 0;
  std::size_t y = 0;
  for (auto n : a.shape.ne)
    if (n != 1) left[x++] = n;
  for (auto n : b.shape.ne)
    if (n != 1) right[y++] = n;
  return left == right;
}
bool GatherEncoding(const format::TensorFormat& f) {
  return f.layout == format::Layout::kDense || f.layout == format::Layout::kGgmlBlocks ||
         (f.layout == format::Layout::kSplit &&
          (f.encoding == format::Encoding::kNvfp4 || f.encoding == format::Encoding::kMxfp8 ||
           f.encoding == format::Encoding::kMxfp4 || f.encoding == format::Encoding::kAffine ||
           f.encoding == format::Encoding::kFp8Scaled ||
           f.encoding == format::Encoding::kExl3Trellis ||
           f.encoding == format::Encoding::kFitqTrellis)) ||
         (f.layout == format::Layout::kExl3Tiles && f.encoding == format::Encoding::kExl3Trellis) ||
         (f.layout == format::Layout::kFitqTiles && f.encoding == format::Encoding::kFitqTrellis) ||
         (f.layout == format::Layout::kTfq6Tiles && f.encoding == format::Encoding::kTfq6) ||
         // Act-order affine (D-133): whole matrices only, each with its own
         // input order (row shards would need equal orders; refused below).
         (f.layout == format::Layout::kPermutedSplit && f.encoding == format::Encoding::kAffine);
}
}  // namespace

std::expected<IndexedPartCost, Error> IndexedPartPlan::Bound(
    const Checkpoint& source, std::span<const TensorAssembly> outputs) {
  if (source.tensors.empty() || source.tensors.size() > kMaxTensors || outputs.empty() ||
      outputs.size() > kMaxTensors || source.files.empty() ||
      source.files.size() > kMaxSourceFiles || !source.components.empty())
    return std::unexpected(Bad("indexed assembly count outside bound", Rule::kBounds));
  for (const auto& f : source.files)
    if (f.name.size() > kMaxNameBytes || f.path.native().size() > 4096)
      return std::unexpected(Bad("indexed source file name outside bound", Rule::kBounds));
  IndexedPartCost cost{};
  std::uint64_t shared_members = 0;  // a kv_b split's second reader of its source
  for (const auto& out : outputs)
    if (out.kv_split && out.kv_split->values) ++shared_members;
  for (const auto& t : source.tensors)
    if (t.name.empty() || t.name.size() > kMaxNameBytes || !NoControlCharacters(t.name))
      return std::unexpected(Bad("indexed source name outside bound", Rule::kBounds));
  for (const auto& out : outputs) {
    if (out.name.empty() || out.name.size() > kMaxNameBytes || !NoControlCharacters(out.name) ||
        out.parts.empty() || out.parts.size() > format::PartList::kMax)
      return std::unexpected(Bad("indexed output outside bound", Rule::kBounds));
    for (const auto& part : out.parts) {
      if (part.sources.empty() || part.sources.size() > source.tensors.size() ||
          !Add(cost.members, part.sources.size()) ||
          cost.members > source.tensors.size() + shared_members)
        return std::unexpected(Bad("indexed members outside bound", Rule::kBounds));
    }
  }
  // Exact reserved vector capacities below: retained names/dispositions;
  // temporary source-extent order and used flags; outputs plus temporary name
  // order; member records and physical order. Charge each heap allocation 64
  // bytes and every output name at twice its maximum extent, conservatively
  // including SSO. std::sort uses bounded stack, included in the 64KiB floor.
  cost.metadata_bytes = 65536 + (8 * 64);
  cost.metadata_bytes +=
      source.tensors.size() * ((2 * sizeof(std::uint32_t)) + sizeof(SourceDisposition) + 1);
  cost.metadata_bytes += outputs.size() * (sizeof(IndexedOutput) + sizeof(std::uint32_t) +
                                           (2 * (kMaxNameBytes + 1)) + 64);
  for (const auto& out : outputs) {
    if (!out.slice_formats.empty()) {
      cost.metadata_bytes += out.slice_formats.size() * sizeof(format::TensorFormat) + 64;
    }
  }
  cost.metadata_bytes += cost.members * (sizeof(IndexedMember) + sizeof(std::uint32_t));
  // Name comparisons inspect at most512 bytes. Both source sorts and output
  // sort are comparison-bounded by a conservative64*n*bit_width(n) allowance;
  // includes all format/member checks and the <=256-file identity checks.
  const auto n = static_cast<std::uint64_t>(source.tensors.size() + outputs.size());
  cost.work_units = (source.files.size() * source.files.size() * 4096ULL) +
                    (64 * n * static_cast<std::uint64_t>(std::bit_width(n)) * (kMaxNameBytes + 1));
  return cost;
}

std::expected<IndexedPartPlan, Error> IndexedPartPlan::Make(
    Checkpoint&& source, std::span<const TensorAssembly> outputs,
    std::span<const SourceDisposition> dispositions, IndexedPartCost prepaid) {
  auto bound = Bound(source, outputs);
  if (!bound) return std::unexpected(bound.error());
  if (prepaid.metadata_bytes < bound->metadata_bytes || prepaid.work_units < bound->work_units ||
      prepaid.members < bound->members || dispositions.size() != source.tensors.size())
    return std::unexpected(
        Bad("indexed assembly lacks complete prepayment/dispositions", Rule::kBounds));
  for (std::size_t i = 0; i < source.files.size(); ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      const auto& a = source.files[i];
      const auto& b = source.files[j];
      if (a.name == b.name || (!a.path.empty() && a.path == b.path) ||
          (a.inode != 0 && a.device == b.device && a.inode == b.inode))
        return std::unexpected(Bad("indexed source file alias"));
    }
  }
  IndexedPartPlan plan;
  plan.cost_ = *bound;
  plan.source_ = std::move(source);
  const auto& tensors = plan.source_.tensors;
  plan.names_.resize(tensors.size());
  std::ranges::iota(plan.names_, std::uint32_t{0});
  std::ranges::sort(plan.names_, [&](auto a, auto b) { return tensors[a].name < tensors[b].name; });
  for (std::size_t i = 1; i < plan.names_.size(); ++i)
    if (tensors[plan.names_[i - 1]].name == tensors[plan.names_[i]].name)
      return std::unexpected(Bad("duplicate indexed source name"));
  std::vector<std::uint32_t> extents(tensors.size());
  std::ranges::iota(extents, std::uint32_t{0});
  for (const auto& t : tensors) {
    if (t.extent.file >= plan.source_.files.size() || t.extent.bytes == 0 ||
        t.extent.offset > plan.source_.files[t.extent.file].bytes ||
        t.extent.bytes > plan.source_.files[t.extent.file].bytes - t.extent.offset)
      return std::unexpected(Bad("indexed source extent outside file"));
    const auto bytes = SourcePartBytes(t);
    if (!bytes || *bytes != t.extent.bytes)
      return std::unexpected(Bad("indexed source part does not match format"));
  }
  std::ranges::sort(extents, [&](auto a, auto b) {
    return std::tie(tensors[a].extent.file, tensors[a].extent.offset) <
           std::tie(tensors[b].extent.file, tensors[b].extent.offset);
  });
  for (std::size_t i = 1; i < extents.size(); ++i) {
    const auto& a = tensors[extents[i - 1]].extent;
    const auto& b = tensors[extents[i]].extent;
    if (a.file == b.file && a.offset + a.bytes > b.offset &&
        !(a == b && MaySharePayload(tensors[extents[i - 1]], tensors[extents[i]])))
      return std::unexpected(Bad("overlapping indexed source extents"));
  }
  std::vector<std::uint32_t> output_names(outputs.size());
  std::ranges::iota(output_names, std::uint32_t{0});
  std::ranges::sort(output_names,
                    [&](auto a, auto b) { return outputs[a].name < outputs[b].name; });
  for (std::size_t i = 1; i < output_names.size(); ++i)
    if (outputs[output_names[i - 1]].name == outputs[output_names[i]].name)
      return std::unexpected(Bad("duplicate indexed output name"));
  std::vector<std::uint8_t> used(tensors.size(), 0);
  // A kv_b split's first half's geometry per source: the second must match it.
  std::vector<std::optional<KvbSplitGeometry>> kv_first(tensors.size());
  plan.outputs_.reserve(outputs.size());
  plan.members_.reserve(static_cast<std::size_t>(bound->members));
  plan.physical_order_.reserve(static_cast<std::size_t>(bound->members));
  for (std::size_t oi = 0; oi < outputs.size(); ++oi) {
    const auto& out = outputs[oi];
    auto out_parts = format::PartsOf(out.format);
    if (!out_parts || out_parts->size() != out.parts.size())
      return std::unexpected(Bad("indexed output part coverage is incomplete"));
    if (out.separate_tensor_scale &&
        (out.relayout_from || out.fold || out.permutation || out.format.params.tensor_scale ||
         out.format.encoding != format::Encoding::kNvfp4 ||
         out.format.layout != format::Layout::kSplit || out.format.shape.rank != 3 ||
         std::ranges::any_of(out.parts,
                             [](const auto& p) { return p.kind != PartAssemblyKind::kMatrices; })))
      return std::unexpected(Bad("invalid separate tensor-scale assembly"));
    // A mapping-declared transpose: one small dense source widened into
    // this F32 table of the transposed shape, by no other transform.
    if (out.transpose &&
        (out.fold != ScalarFold::kIdentity || out.permutation || out.relayout_from ||
         out.kv_split || out.separate_tensor_scale || out.non_expert_3d || out.parts.size() != 1 ||
         out.parts[0].part != format::PartRole::kData ||
         out.parts[0].kind != PartAssemblyKind::kCopy || out.parts[0].sources.size() != 1 ||
         out.format.encoding != format::Encoding::kF32 ||
         out.format.layout != format::Layout::kDense || out.format.stacked != 1 ||
         out.format.params != format::EncodingParams{} || out.format.shape.rank != 2 ||
         out.transpose->rows == 0 || out.transpose->cols == 0 ||
         out.format.shape.ne[0] != out.transpose->rows ||
         out.format.shape.ne[1] != out.transpose->cols ||
         out.transpose->rows * out.transpose->cols > (std::uint64_t{1} << 18U)))
      return std::unexpected(Bad("invalid indexed transpose"));
    const bool scalar_fp8 = out.format.encoding == format::Encoding::kFp8Scaled &&
                            out.format.layout == format::Layout::kSplit &&
                            out.format.shape.rank == 2 && out.format.stacked == 1 &&
                            out.format.params.block_rows == out.format.shape.ne[1] &&
                            out.format.params.block_cols == out.format.shape.ne[0];
    const auto basis = std::ranges::find_if(out.parts, [&](const auto& p) {
      return p.part != format::PartRole::kTensorScale &&
             !(scalar_fp8 && p.part == format::PartRole::kBlockScales);
    });
    if (basis == out.parts.end())
      return std::unexpected(Bad("indexed output lacks a non-scalar part"));
    for (const auto& part : out.parts) {
      const bool shared = (basis->kind == PartAssemblyKind::kRows ||
                           basis->kind == PartAssemblyKind::kInterleavedRows) &&
                          (part.part == format::PartRole::kTensorScale ||
                           (scalar_fp8 && part.part == format::PartRole::kBlockScales));
      if (part.kind != (shared ? PartAssemblyKind::kSharedTensorScale : basis->kind) ||
          (!shared && part.sources.size() != basis->sources.size()))
        return std::unexpected(Bad("indexed multipart assembly disagrees on grouping"));
      if (!shared) {
        for (std::size_t i = 0; i < part.sources.size(); ++i) {
          if (part.sources[i] >= tensors.size() || basis->sources[i] >= tensors.size() ||
              tensors[part.sources[i]].format != tensors[basis->sources[i]].format)
            return std::unexpected(Bad("indexed multipart member geometry disagrees"));
        }
      }
    }
    std::array<bool, format::PartList::kMax> seen{};
    for (const auto& assembly : out.parts) {
      std::size_t pi = 0;
      while (pi < out_parts->size() && (*out_parts)[pi].role != assembly.part) ++pi;
      if (pi == out_parts->size() || seen[pi])
        return std::unexpected(Bad("duplicate or unknown indexed output part"));
      seen[pi] = true;
      const auto kind = assembly.kind;
      const bool single =
          kind == PartAssemblyKind::kCopy || kind == PartAssemblyKind::kDenseReshape ||
          kind == PartAssemblyKind::kSharedTensorScale || kind == PartAssemblyKind::kKvbSplit;
      const bool relaid = out.relayout_from.has_value();
      // A folded output's permutation reorders its source.
      auto unfolded = out.format;
      if (out.fold) {
        if (assembly.sources.empty() || assembly.sources.front() >= tensors.size())
          return std::unexpected(Bad("indexed fold source missing"));
        unfolded.encoding = tensors[assembly.sources.front()].format.encoding;
        if (!IsFoldSourceEncoding(unfolded.encoding))
          return std::unexpected(Bad("invalid indexed fold source encoding"));
      }
      const bool interleaved = kind == PartAssemblyKind::kInterleavedRows;
      const bool atom_table = relaid && out.format.layout == format::Layout::kScaleAtoms;
      // A copied expert table may be a gate_up stacked at its source
      // (stacked 2: its gate's atoms, then its up's).
      // A declared W4A4 NVFP4 matrix keeps its tensor scale, copied.
      const bool nvfp4_matrix = out.format.stacked == 1 && out.format.shape.rank == 2 &&
                                out.format.encoding == format::Encoding::kNvfp4 &&
                                out.format.params.fp4_inputs && out.format.params.tensor_scale;
      const bool atom_matrix =
          atom_table && kind == PartAssemblyKind::kCopy &&
          ((out.format.stacked == 1 && out.format.encoding == format::Encoding::kMxfp8 &&
            out.format.shape.rank == 2) ||
           nvfp4_matrix ||
           ((out.format.stacked == 1 || out.format.stacked == 2) &&
            (out.format.encoding == format::Encoding::kNvfp4 ||
             out.format.encoding == format::Encoding::kMxfp8) &&
            out.format.shape.rank == 3 && !out.permutation));
      const bool row_table = relaid && out.format.layout == format::Layout::kRowInterleaved;
      if (relaid &&
          ((out.permutation && !atom_matrix) || out.fold ||
           *out.relayout_from != format::Layout::kSplit ||
           (atom_table &&
            ((!atom_matrix &&
              (kind != PartAssemblyKind::kMatrices || out.format.shape.rank != 3)) ||
             (out.format.params.tensor_scale && !nvfp4_matrix) || out.format.stacked == 0 ||
             (assembly.part != format::PartRole::kCodes &&
              assembly.part != format::PartRole::kBlockScales &&
              (!nvfp4_matrix || assembly.part != format::PartRole::kTensorScale)))) ||
           (row_table && (out.format.shape.rank != 2 || out.format.stacked != 1 ||
                          (assembly.part == format::PartRole::kData
                               ? !interleaved
                               : (assembly.part != format::PartRole::kTensorScale ||
                                  kind != PartAssemblyKind::kSharedTensorScale)))) ||
           (!atom_table && !row_table)))
        return std::unexpected(Bad("invalid indexed relayout"));
      if (interleaved && (!row_table || assembly.sources.size() % 2 != 0))
        return std::unexpected(Bad("invalid indexed row interleave"));
      if (kind == PartAssemblyKind::kScalars &&
          (out.permutation || out.fold || relaid || out.parts.size() != 1 ||
           assembly.part != format::PartRole::kData ||
           out.format.encoding != format::Encoding::kF32 ||
           out.format.layout != format::Layout::kDense || out.format.shape.rank != 1 ||
           // One source per element, or one broadcast to every element
           // (a table's one scalar tensor scale for all its experts).
           // or one stacked table's vector of a scalar an expert, each
           // divided at import (ScalarFold::kDivide).
           (out.format.shape.ne[0] != assembly.sources.size() &&
            (assembly.sources.size() != 1 || out.format.shape.ne[0] > (std::uint64_t{1} << 16) ||
             assembly.sources[0] >= tensors.size() ||
             !(tensors[assembly.sources[0]].affine_pack
                   ? tensors[assembly.sources[0]].affine_pack->kind ==
                         AffinePackKind::kBroadcastScalar
                   : tensors[assembly.sources[0]].scalar_fold == ScalarFold::kDivide &&
                         tensors[assembly.sources[0]].extent.bytes ==
                             4 * out.format.shape.ne[0])))))
        return std::unexpected(Bad("invalid indexed scalar gather"));
      auto permutation_format = unfolded;
      if (atom_matrix) permutation_format.layout = *out.relayout_from;
      if ((single && assembly.sources.size() != 1) ||
          (out.permutation &&
           (kind != PartAssemblyKind::kCopy && kind != PartAssemblyKind::kDenseReshape)) ||
          (out.permutation && out.permutation->format() != permutation_format) ||
          // A widened squeezed parameter: the reshape's same elements, each
          // widened in place (WidenUndeclaredParameters).
          (out.fold &&
           ((kind != PartAssemblyKind::kCopy &&
             (kind != PartAssemblyKind::kDenseReshape || *out.fold != ScalarFold::kIdentity ||
              out.permutation || out.transpose)) ||
            out.parts.size() != 1 || out.format.layout != format::Layout::kDense ||
            out.format.encoding != format::Encoding::kF32)))
        return std::unexpected(Bad("invalid indexed assembly transform"));
      const bool kvb = kind == PartAssemblyKind::kKvbSplit;
      if (kvb != out.kv_split.has_value() ||
          (kvb && (out.permutation || out.fold || relaid || out.parts.size() != 1 ||
                   assembly.part != format::PartRole::kData ||
                   out.format.layout != format::Layout::kDense || out.format.shape.rank != 3 ||
                   out.format.stacked != 1 || !IsFoldSourceEncoding(out.format.encoding))))
        return std::unexpected(Bad("invalid indexed kv_b split"));
      if (out.trim_zero_tail &&
          (out.permutation || out.fold || out.transpose || relaid || out.kv_split ||
           out.separate_tensor_scale || out.parts.size() != 1 ||
           assembly.part != format::PartRole::kData ||
           (kind != PartAssemblyKind::kCopy && kind != PartAssemblyKind::kMatrices) ||
           out.format.layout != format::Layout::kDense || out.format.stacked != 1 ||
           !IsFoldSourceEncoding(out.format.encoding) ||
           (kind == PartAssemblyKind::kCopy && out.format.shape.rank != 1) ||
           (kind == PartAssemblyKind::kMatrices && out.format.shape.rank != 2)))
        return std::unexpected(Bad("invalid indexed trimmed zero-tail assembly"));
      if (out.transcode_from &&
          (out.permutation || out.fold || out.transpose || relaid || out.kv_split ||
           out.separate_tensor_scale || out.trim_zero_tail || out.parts.size() != 1 ||
           assembly.part != format::PartRole::kData || kind != PartAssemblyKind::kCopy ||
           out.format.layout != format::Layout::kGgmlBlocks || out.format.shape.rank != 2 ||
           out.format.stacked != 1 || !IsFoldSourceEncoding(*out.transcode_from) ||
           (out.format.encoding != format::Encoding::kQ4_K &&
            out.format.encoding != format::Encoding::kQ4_0 &&
            out.format.encoding != format::Encoding::kQ4_1)))
        return std::unexpected(Bad("invalid indexed transcode assembly"));
      // Each of a split's pair reads the source once: bit 1 is any other use.
      std::uint8_t use = 1;
      if (kvb) use = out.kv_split->values ? std::uint8_t{4} : std::uint8_t{2};
      std::uint64_t destination = 0;
      std::uint64_t rows = 0;
      std::uint64_t ordinal = 0;
      // An interleaved table's row stride: a row's codes and its scales.
      std::optional<std::uint64_t> stride;
      if (interleaved)
        if (auto bytes = format::RowBytes(out.format, format::PartRole::kData)) stride = *bytes;
      if (interleaved && (!stride || *stride == 0))
        return std::unexpected(Bad("invalid indexed row interleave"));
      const std::uint64_t part_cap = [&]() -> std::uint64_t {
        if (kind != PartAssemblyKind::kMatrices || out.slice_formats.empty())
          return (*out_parts)[pi].bytes;
        std::uint64_t sum = 0;
        for (const auto& sf : out.slice_formats) {
          const auto sp = format::PartsOf(sf);
          const auto pe = sp ? sp->Find(assembly.part) : std::nullopt;
          if (!pe || !Add(sum, pe->bytes)) return 0;
        }
        return sum;
      }();
      for (auto si : assembly.sources) {
        if (si >= tensors.size() || (kvb ? (used[si] & (use | 1U)) != 0 : used[si] != 0) ||
            dispositions[si].kind != SourceDispositionKind::kRouted || dispositions[si].rule != 0)
          return std::unexpected(Bad("indexed source missing, repeated or excluded"));
        const auto& t = tensors[si];
        // A relayout's sources: the output's encoding in the source layout,
        // one matrix each (their tensor scales gathered elsewhere).
        // A fold's source becomes its F32 output, the shape unchanged.
        auto as_output = t.format;
        const bool het_slice = kind == PartAssemblyKind::kMatrices && !out.slice_formats.empty();
        if (het_slice) {
          if (ordinal >= out.slice_formats.size() || t.format != out.slice_formats[ordinal])
            return std::unexpected(Bad("heterogeneous expert slice format disagrees"));
          as_output.params = out.format.params;
        }
        // The output's W4A4 declaration (SameEncoding) is no source's.
        if (as_output.encoding == format::Encoding::kNvfp4 && !as_output.params.fp4_inputs)
          as_output.params.fp4_inputs = out.format.params.fp4_inputs;
        if (scalar_fp8 && t.format.encoding == format::Encoding::kFp8Scaled &&
            t.format.params.block_rows == t.format.shape.ne[1] &&
            t.format.params.block_cols == t.format.shape.ne[0])
          as_output.params.block_rows = out.format.params.block_rows;
        if (out.fold && IsFoldSourceEncoding(t.format.encoding))
          as_output.encoding = format::Encoding::kF32;
        if (out.transcode_from && t.format.encoding == *out.transcode_from &&
            t.format.layout == format::Layout::kDense) {
          as_output.encoding = out.format.encoding;
          as_output.layout = out.format.layout;
        }
        if (out.separate_tensor_scale) {
          if (!t.format.params.tensor_scale)
            return std::unexpected(Bad("source lacks separated tensor scale"));
          as_output.params.tensor_scale = false;
        }
        if (atom_table) {
          as_output.layout = out.format.layout;
          as_output.stacked = out.format.stacked;
          as_output.params.tensor_scale = nvfp4_matrix;
        }
        const bool scalar = kind == PartAssemblyKind::kScalars;
        // An interleaved pair: a block's codes, then its scales.
        const auto lane_part =
            ordinal % 2 == 0 ? format::PartRole::kCodes : format::PartRole::kBlockScales;
        if (row_table) as_output.layout = out.format.layout;
        bool part_ok = false;
        const bool mistral_mxfp4_ggml =
            t.mistral_mxfp4_packed && t.part == format::PartRole::kCodes &&
            t.format.encoding == format::Encoding::kMxfp4 &&
            t.format.layout == format::Layout::kSplit && assembly.part == format::PartRole::kData &&
            out.format.encoding == format::Encoding::kMxfp4 &&
            out.format.layout == format::Layout::kGgmlBlocks;
        if (mistral_mxfp4_ggml) {
          as_output.layout = format::Layout::kGgmlBlocks;
        }
        if (scalar) {
          part_ok = t.part == format::PartRole::kTensorScale && SourcePartBytes(t) &&
                    t.extent.bytes == *SourcePartBytes(t) && t.format.params.tensor_scale &&
                    t.format.stacked == 1;
        } else {
          const bool role_ok = mistral_mxfp4_ggml ? true
                                                  : (interleaved ? (t.part == lane_part)
                                                                 : (t.part == assembly.part));
          part_ok = role_ok && SameEncoding(as_output, out.format) &&
                    (!relaid || (t.format.layout == *out.relayout_from && t.format.stacked == 1));
        }
        if (!part_ok) return std::unexpected(Bad("indexed assembly changes part or encoding"));
        bool valid = false;
        switch (kind) {
          case PartAssemblyKind::kCopy: {
            // A transpose's source holds the output's shape transposed.
            auto shape = out.format.shape;
            if (out.transpose) std::swap(shape.ne[0], shape.ne[1]);
            const auto pad128 = [](std::uint64_t n) { return ((n + 127U) / 128U) * 128U; };
            if (out.trim_zero_tail) {
              valid = t.format.layout == format::Layout::kDense && t.format.shape.rank == 1 &&
                      out.format.shape.rank == 1 && out.format.shape.ne[0] < t.format.shape.ne[0] &&
                      pad128(out.format.shape.ne[0]) == t.format.shape.ne[0];
            } else if (out.transcode_from) {
              valid = IsFoldSourceEncoding(t.format.encoding) &&
                      t.format.encoding == *out.transcode_from &&
                      t.format.layout == format::Layout::kDense && t.format.shape.rank == 2 &&
                      t.format.stacked == 1 && out.format.layout == format::Layout::kGgmlBlocks &&
                      (out.format.encoding == format::Encoding::kQ4_K ||
                       out.format.encoding == format::Encoding::kQ4_0 ||
                       out.format.encoding == format::Encoding::kQ4_1) &&
                      as_output == out.format && !t.scalar_storage && !t.csf && !t.affine_pack &&
                      !t.scalar_fold;
            } else if (out.fold) {
              valid = IsFoldSourceEncoding(t.format.encoding) &&
                      out.format.encoding == format::Encoding::kF32 &&
                      SameEncoding(as_output, out.format) &&
                      t.format.layout == format::Layout::kDense && as_output.shape == shape &&
                      (!out.transpose || (t.format.stacked == 1 && !t.scalar_storage && !t.csf &&
                                          !t.affine_pack && !t.scalar_fold));
            } else {
              valid = as_output == out.format;
            }
            break;
          }
          case PartAssemblyKind::kDenseReshape:
            valid = out.fold ? (t.format.layout == format::Layout::kDense &&
                                IsFoldSourceEncoding(t.format.encoding) && !t.scalar_storage &&
                                !t.scalar_fold && DenseReshape(as_output, out.format))
                             : DenseReshape(t.format, out.format);
            break;
          case PartAssemblyKind::kRows:
            if (out.format.layout == format::Layout::kPermutedSplit)
              return std::unexpected(
                  Bad("row shards of an act-order weight would need one input order; refused"));
            valid = ((out.format.encoding != format::Encoding::kFp8Scaled &&
                      GatherEncoding(out.format)) ||
                     (scalar_fp8 && assembly.part == format::PartRole::kCodes)) &&
                    out.format.stacked == 1 && out.format.shape.rank == 2 &&
                    t.format.shape.rank == 2 && t.format.shape.ne[0] == out.format.shape.ne[0] &&
                    assembly.part != format::PartRole::kTensorScale &&
                    Add(rows, t.format.shape.ne[1]);
            break;
          case PartAssemblyKind::kMatrices: {
            const auto pad128 = [](std::uint64_t n) { return ((n + 127U) / 128U) * 128U; };
            if (out.trim_zero_tail) {
              valid = out.format.layout == format::Layout::kDense && out.format.stacked == 1 &&
                      out.format.shape.rank == 2 && t.format.shape.rank == 1 &&
                      out.format.shape.ne[0] < t.format.shape.ne[0] &&
                      pad128(out.format.shape.ne[0]) == t.format.shape.ne[0] &&
                      out.format.shape.ne[1] == assembly.sources.size();
            } else if (relaid) {
              valid = t.format.shape.rank == 2 && t.format.shape.ne[0] == out.format.shape.ne[0] &&
                      t.format.shape.ne[1] * out.format.stacked == out.format.shape.ne[1] &&
                      out.format.shape.ne[2] * out.format.stacked == assembly.sources.size();
            } else {
              valid =
                  GatherEncoding(out.format) && out.format.stacked == 1 &&
                  t.format.shape.ne[0] == out.format.shape.ne[0] &&
                  ((out.format.shape.rank == 3 && t.format.shape.rank == 2 &&
                    t.format.shape.ne[1] == out.format.shape.ne[1] &&
                    out.format.shape.ne[2] == assembly.sources.size()) ||
                   (out.format.layout == format::Layout::kDense && out.format.shape.rank == 2 &&
                    t.format.shape.rank == 1 && out.format.shape.ne[1] == assembly.sources.size()));
            }
            break;
          }
          case PartAssemblyKind::kScalars:
            valid = true;  // checked above: a 4-byte tensor scale each
            break;
          case PartAssemblyKind::kInterleavedRows:
            valid = t.format.shape.rank == 2 && t.format.shape.ne[0] == out.format.shape.ne[0] &&
                    (ordinal % 2 == 0 ? Add(rows, t.format.shape.ne[1])
                                      : tensors[assembly.sources[ordinal - 1]].format == t.format);
            break;
          case PartAssemblyKind::kKvbSplit: {
            const auto& g = *out.kv_split;
            const std::uint64_t element = out.format.encoding == format::Encoding::kF32 ? 4U : 2U;
            valid =
                t.format.layout == format::Layout::kDense && t.format.stacked == 1 &&
                t.format.shape.rank == 2 && t.format.encoding == out.format.encoding &&
                g.element_bytes == element && t.format.shape.ne[0] == g.lora &&
                t.format.shape.ne[1] == g.heads * (g.nope + g.v) &&
                out.format.shape.ne[2] == g.heads &&
                (g.values ? out.format.shape.ne[0] == g.lora && out.format.shape.ne[1] == g.v
                          : out.format.shape.ne[0] == g.nope && out.format.shape.ne[1] == g.lora);
            break;
          }
          case PartAssemblyKind::kSharedTensorScale:
            valid = ((out.format.encoding == format::Encoding::kNvfp4 &&
                      assembly.part == format::PartRole::kTensorScale) ||
                     (scalar_fp8 && assembly.part == format::PartRole::kBlockScales)) &&
                    out.format.shape.rank == 2 && t.format.shape.rank == 2 &&
                    out.format.stacked == 1 && t.format.shape.ne[0] == out.format.shape.ne[0] &&
                    SourcePartBytes(t) && t.extent.bytes == *SourcePartBytes(t);
            break;
        }
        if (!valid) return std::unexpected(Bad("indexed assembly geometry mismatch"));
        const bool is_csf = t.csf.has_value();
        const bool atoms = atom_table && assembly.part == format::PartRole::kBlockScales;
        const auto block = format::Info(t.format.encoding).block_elements;
        std::optional<std::uint64_t> row_bytes;
        if (interleaved)
          if (auto bytes = format::RowBytes(t.format, t.part)) row_bytes = *bytes;
        if (interleaved && !row_bytes)
          return std::unexpected(Bad("invalid indexed row interleave"));
        const std::uint64_t elem_size = (t.format.encoding == format::Encoding::kF32) ? 4U : 2U;
        const std::uint64_t matrix_rows = t.format.shape.rank == 3
                                              ? t.format.shape.ne[1] * t.format.shape.ne[2]
                                              : t.format.shape.ne[1];
        const bool stacked_atoms =
            relaid && atoms && out.format.stacked == 2 && matrix_rows % format::kScaleAtomRows != 0;
        const std::uint64_t cols = block == 0 ? 0 : t.format.shape.ne[0] / block;
        // A transposed or de-interleaved plane stack's block scales written
        // in scale atoms where the table is relaid into them (its codes keep
        // their rows: scale atoms' codes are split's).
        auto pack = t.affine_pack;
        if (pack && atoms &&
            (pack->kind == AffinePackKind::kTransposePlanes ||
             pack->kind == AffinePackKind::kDeinterleavePlanes))
          pack->scale_atoms = true;
        // A narrower stored scale part's elements (a tensor scale's one, a
        // block-FP8 matrix's block scales), each widened to F32.
        const std::uint64_t stored_elements =
            t.scalar_storage
                ? t.extent.bytes / (*t.scalar_storage == format::Encoding::kF32
                                        ? 4U
                                        : (*t.scalar_storage == format::Encoding::kE8M0 ? 1U : 2U))
                : 0;
        if (t.scalar_storage && out.permutation)
          return std::unexpected(Bad("a widened scale part under a head permutation"));
        // A division's divisor is read at planning (Build); never assumed.
        if ((t.scalar_fold == ScalarFold::kDivide) != t.scalar_divisor.has_value() ||
            (t.scalar_fold == ScalarFold::kDivide && !t.scalar_storage))
          return std::unexpected(Bad("a scalar division without its planned divisor"));
        auto route = [&]() -> std::expected<PartRoutePlan, Error> {
          if (kvb) return PartRoutePlan::KvbSplit(*out.kv_split);
          if (out.transpose) return PartRoutePlan::TransposeFold(*out.transpose, t.format.encoding);
          if (pack) return PartRoutePlan::AffineUnpack(*pack, out.permutation);
          if (is_csf)
            return PartRoutePlan::Csf(t.csf->codec, matrix_rows, cols, atoms, t.csf->exceptions);
          if (t.mistral_bf16_mxfp8) {
            if (assembly.part == format::PartRole::kBlockScales) {
              if (stacked_atoms) {
                return PartRoutePlan::MistralUe8m0(t.extent.bytes / 4U, matrix_rows, cols,
                                                   (ordinal % 2) * matrix_rows, 2 * matrix_rows);
              }
              if (atoms) {
                return PartRoutePlan::MistralUe8m0(t.extent.bytes / 4U, matrix_rows, cols);
              }
              return PartRoutePlan::MistralUe8m0(t.extent.bytes / 4U);
            }
            if (assembly.part == format::PartRole::kCodes) {
              return PartRoutePlan::MistralMxfp8Codes(t.extent.bytes / 2U, t.mistral_qscales);
            }
            return std::unexpected(Bad("unsupported Mistral MXFP8 part role"));
          }
          if (mistral_mxfp4_ggml) {
            if (t.mistral_mxfp4_scales) {
              return PartRoutePlan::MistralMxfp4Blocks(t.extent.bytes, t.mistral_mxfp4_scales);
            }
            if (t.mistral_mxfp4_scale_extent) {
              return PartRoutePlan::MistralMxfp4BlocksDeferred(t.extent.bytes,
                                                               t.mistral_mxfp4_scale_extent->bytes);
            }
            return std::unexpected(Bad("Mistral MXFP4 block route missing scales or scale extent"));
          }
          if (t.scalar_storage) {
            return PartRoutePlan::Fold(
                t.scalar_fold.value_or(ScalarFold::kIdentity), stored_elements, *t.scalar_storage,
                t.scalar_divisor ? std::bit_cast<float>(*t.scalar_divisor) : 1.0F);
          }
          if (interleaved) {
            return PartRoutePlan::Strided(t.format.shape.ne[1], *row_bytes, *stride,
                                          ordinal % 2 == 0 ? 0 : *stride - *row_bytes);
          }
          if (out.permutation && out.fold)
            return PartRoutePlan::PermuteFold(*out.permutation, assembly.part, *out.fold);
          if (out.permutation && atoms) return PartRoutePlan::PermuteScaleAtoms(*out.permutation);
          if (out.permutation) return PartRoutePlan::Permute(*out.permutation, assembly.part);
          if (out.fold)
            return PartRoutePlan::Fold(*out.fold, t.extent.bytes / elem_size, t.format.encoding);
          if (stacked_atoms)
            return PartRoutePlan::ScaleAtoms(matrix_rows, cols, (ordinal % 2) * matrix_rows,
                                             2 * matrix_rows);
          if (atoms) {
            if (t.format.shape.rank == 3 && t.format.shape.ne[1] % format::kScaleAtomRows != 0) {
              return PartRoutePlan::ScaleAtoms(t.format.shape.ne[1], cols, 0, 0,
                                               t.format.shape.ne[2]);
            }
            return PartRoutePlan::ScaleAtoms(matrix_rows, cols);
          }
          if (out.trim_zero_tail) {
            return PartRoutePlan::TrimZeroTail(t.extent.bytes, out.format.shape.ne[0] * elem_size);
          }
          if (out.transcode_from) {
            return PartRoutePlan::Quantize(*out.transcode_from, out.format.encoding,
                                           out.format.shape.ne[1], out.format.shape.ne[0]);
          }
          return PartRoutePlan::Copy(t.extent.bytes);
        }();
        const auto t_part = t.affine_pack ? ([&]() -> std::optional<format::PartExtent> {
          const auto p = format::PartsOf(t.format);
          return p ? p->Find(t.part) : std::nullopt;
        }())
                                          : std::nullopt;
        const std::uint64_t produced = [&]() -> std::uint64_t {
          if (kvb) return route ? route->output_bytes() : 0U;
          if (t.affine_pack) return t_part ? t_part->bytes : 0U;
          if (is_csf) return matrix_rows * cols;
          if (t.mistral_bf16_mxfp8) {
            return assembly.part == format::PartRole::kBlockScales ? t.extent.bytes / 4U
                                                                   : t.extent.bytes / 2U;
          }
          if (mistral_mxfp4_ggml) {
            return (t.extent.bytes / 16U) * 17U;
          }
          if (t.scalar_storage) return stored_elements * 4U;
          if (out.fold) return (t.extent.bytes / elem_size) * 4U;
          if (out.trim_zero_tail) return out.format.shape.ne[0] * elem_size;
          if (out.transcode_from) return route ? route->output_bytes() : 0U;
          if (atoms) return route ? route->output_bytes() : 0U;
          return t.extent.bytes;
        }();
        // The output range it writes in (an interleaved lane's rows' span).
        const std::uint64_t span = route ? route->span() : 0;
        if (!route || route->input_bytes() != t.extent.bytes || route->output_bytes() != produced ||
            destination > part_cap || span > part_cap - destination)
          return std::unexpected(Bad("indexed assembly byte coverage mismatch"));
        plan.members_.push_back({.source = si,
                                 .output = static_cast<std::uint32_t>(oi),
                                 .part = assembly.part,
                                 .extent = t.extent,
                                 .destination = destination,
                                 .route = *route});
        // An interleaved pair's codes and scales, or a stacked gate/up's
        // half-atom scale bands, share one destination span.
        if ((!interleaved && !stacked_atoms) || ordinal % 2 == 1) destination += span;
        if (kvb) {
          auto& first = kv_first[si];
          auto mine = *out.kv_split;
          mine.values = false;
          if (first && *first != mine)
            return std::unexpected(Bad("kv_b split halves disagree on geometry"));
          first = mine;
        }
        used[si] |= use;
        ++ordinal;
      }
      if (destination != part_cap ||
          ((kind == PartAssemblyKind::kRows || interleaved) && rows != out.format.shape.ne[1]))
        return std::unexpected(Bad("indexed assembly does not cover output part"));
    }
    plan.outputs_.push_back({.name = out.name,
                             .format = out.format,
                             .parts = *out_parts,
                             .relayout_from = out.relayout_from,
                             .transcode_from = out.transcode_from,
                             .slice_formats = out.slice_formats});
  }
  for (std::size_t i = 0; i < dispositions.size(); ++i) {
    const auto& d = dispositions[i];
    // A split source feeds both of its pair (a lone half drops the other's rows).
    if (used[i] == 2 || used[i] == 4)
      return std::unexpected(Bad("indexed kv_b split lacks its pair"));
    if ((d.kind == SourceDispositionKind::kRouted && (used[i] == 0 || d.rule != 0)) ||
        ((d.kind == SourceDispositionKind::kSemantic ||
          d.kind == SourceDispositionKind::kAuxiliary) &&
         (used[i] != 0 || d.rule == 0)) ||
        (d.kind != SourceDispositionKind::kRouted && d.kind != SourceDispositionKind::kSemantic &&
         d.kind != SourceDispositionKind::kAuxiliary))
      return std::unexpected(Bad("indexed source disposition is incomplete"));
  }
  plan.dispositions_.assign(dispositions.begin(), dispositions.end());
  plan.physical_order_.resize(plan.members_.size());
  std::ranges::iota(plan.physical_order_, std::uint32_t{0});
  std::ranges::sort(plan.physical_order_, [&](auto a, auto b) {
    return std::tie(plan.members_[a].extent.file, plan.members_[a].extent.offset) <
           std::tie(plan.members_[b].extent.file, plan.members_[b].extent.offset);
  });
  return plan;
}

std::optional<std::uint32_t> IndexedPartPlan::FindSource(std::string_view name) const {
  auto at = std::ranges::lower_bound(
      names_, name, {}, [&](std::uint32_t i) { return std::string_view(source_.tensors[i].name); });
  if (at == names_.end() || source_.tensors[*at].name != name) return std::nullopt;
  return *at;
}
std::uint64_t IndexedPartPlan::route_workspace_bytes() const {
  std::uint64_t bytes = 0;
  for (const auto& member : members_) bytes = std::max(bytes, member.route.workspace_bytes());
  return bytes;
}
}  // namespace llmp::import
