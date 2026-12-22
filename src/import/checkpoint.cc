// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "import/checkpoint.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "import/error.h"
#include "import/files.h"
#include "spec/mapping.h"
#include "spec/spec.h"

namespace llmp::import {

std::optional<std::uint64_t> SourcePartBytes(const Tensor& tensor) {
  const auto parts = format::PartsOf(tensor.format);
  const auto part = parts ? parts->Find(tensor.part) : std::nullopt;
  if (!part) return std::nullopt;
  if (tensor.csf) {
    if (tensor.part != format::PartRole::kBlockScales || tensor.format.shape.rank != 2)
      return std::nullopt;
    const auto block = format::Info(tensor.format.encoding).block_elements;
    if (block == 0) return std::nullopt;
    const std::uint64_t rows = tensor.format.shape.ne[1];
    const std::uint64_t cols = tensor.format.shape.ne[0] / block;
    if (rows % 16 != 0 || rows * cols > 0x00ffffffu) return std::nullopt;
    if (tensor.csf->codec == CsfCodec::kNvfp4Csf) {
      if (cols % 2 != 0) return std::nullopt;
      return rows + ((rows * cols) / 2);
    }
    if (tensor.csf->codec == CsfCodec::kMxfp4Csf) {
      if (cols % 8 != 0) return std::nullopt;
      return rows + ((rows * cols) / 8);
    }
    return std::nullopt;
  }
  if (tensor.affine_pack) {
    switch (tensor.affine_pack->kind) {
      case AffinePackKind::kAwqCodes:
        return (tensor.affine_pack->k * (tensor.affine_pack->n / 8)) * 4;
      case AffinePackKind::kAwqZeros:
        return ((tensor.affine_pack->k / tensor.affine_pack->group) * (tensor.affine_pack->n / 8)) *
               4;
      case AffinePackKind::kGptqCodes:
      case AffinePackKind::kRowPackedCodes: {
        const std::uint64_t pack = 32U / tensor.affine_pack->bits;
        return ((tensor.affine_pack->k / pack) * tensor.affine_pack->n) * 4;
      }
      case AffinePackKind::kGptqZeros: {
        const std::uint64_t pack = 32U / tensor.affine_pack->bits;
        return ((tensor.affine_pack->k / tensor.affine_pack->group) *
                (tensor.affine_pack->n / pack)) *
               4;
      }
      case AffinePackKind::kTransposeScales:
        return (tensor.affine_pack->k / tensor.affine_pack->group) * tensor.affine_pack->n *
               tensor.affine_pack->scale_bytes;
      case AffinePackKind::kDeinterleaveRows:
        return tensor.affine_pack->k * tensor.affine_pack->n * 2 * tensor.affine_pack->scale_bytes;
      case AffinePackKind::kDeinterleavePlanes:
        return tensor.affine_pack->planes * tensor.affine_pack->k * 2 * tensor.affine_pack->n *
               tensor.affine_pack->scale_bytes;
      case AffinePackKind::kInputOrder:  // K I32 group indices
        return tensor.affine_pack->k * 4;
      case AffinePackKind::kBroadcastScalar:
        return 4;
      case AffinePackKind::kTransposePlanes:
        return tensor.affine_pack->planes * tensor.affine_pack->k * tensor.affine_pack->n;
    }
    return std::nullopt;
  }
  if (tensor.mistral_bf16_mxfp8) {
    if (tensor.format.encoding != format::Encoding::kMxfp8 ||
        tensor.format.layout != format::Layout::kSplit || tensor.format.shape.rank != 2) {
      return std::nullopt;
    }
    if (tensor.part == format::PartRole::kCodes) return part->bytes * 2U;
    if (tensor.part == format::PartRole::kBlockScales) return part->bytes * 4U;
    return std::nullopt;
  }
  if (!tensor.scalar_storage) return part->bytes;
  // An HF block-FP8 matrix's BF16, F16 or E8M0 block scales.
  if (tensor.part == format::PartRole::kBlockScales &&
      tensor.format.encoding == format::Encoding::kFp8Scaled &&
      tensor.format.layout == format::Layout::kSplit && tensor.format.stacked == 1 &&
      !tensor.scalar_fold && !tensor.csf && part->bytes % 4 == 0) {
    if (*tensor.scalar_storage == format::Encoding::kBF16 ||
        *tensor.scalar_storage == format::Encoding::kF16)
      return part->bytes / 2;
    if (*tensor.scalar_storage == format::Encoding::kE8M0) return part->bytes / 4;
  }
  // A stacked table's F32 tensor scale an expert, each divided at import
  // (ScalarFold::kDivide): its whole part.
  if (tensor.part == format::PartRole::kTensorScale &&
      tensor.format.encoding == format::Encoding::kNvfp4 && tensor.format.params.tensor_scale &&
      tensor.format.stacked == 1 && *tensor.scalar_storage == format::Encoding::kF32 &&
      tensor.scalar_fold == ScalarFold::kDivide && part->bytes % 4 == 0)
    return part->bytes;
  if (tensor.part != format::PartRole::kTensorScale ||
      tensor.format.encoding != format::Encoding::kNvfp4 || !tensor.format.params.tensor_scale ||
      tensor.format.stacked != 1 || part->bytes != 4)
    return std::nullopt;
  if (*tensor.scalar_storage == format::Encoding::kF32 && tensor.scalar_fold.has_value()) {
    return 4;
  }
  if (*tensor.scalar_storage != format::Encoding::kBF16 &&
      *tensor.scalar_storage != format::Encoding::kF16)
    return std::nullopt;
  return 2;
}

const Tensor* Checkpoint::FindTensor(std::string_view name) const {
  const auto found = std::ranges::find(tensors, name, &Tensor::name);
  return found == tensors.end() ? nullptr : &*found;
}

const MetaValue* Checkpoint::FindValue(std::string_view key) const {
  const auto found = std::ranges::lower_bound(metadata, key, {}, &MetaEntry::key);
  return found == metadata.end() || found->key != key ? nullptr : &found->value;
}

std::expected<void, Error> Checkpoint::Read(const Extent& extent, std::uint64_t offset,
                                            std::span<std::byte> out) const {
  if (extent.file >= files.size() || offset > extent.bytes || out.size() > extent.bytes - offset) {
    return std::unexpected(Error{.rule = Rule::kBounds,
                                 .reason = "a read outside its tensor's extent",
                                 .file = extent.file});
  }
  const SourceFile& source = files[extent.file];
  if (source.path.empty()) {
    return std::unexpected(Error{.rule = Rule::kIo,
                                 .reason = "a checkpoint parsed from memory has no file to read",
                                 .file = extent.file});
  }
  auto f = OpenCheckpointFile(source.path, extent.file);
  if (!f) {
    return std::unexpected(f.error());
  }
  if (f->device != source.device || f->inode != source.inode) {
    return std::unexpected(Error{.rule = Rule::kIo,
                                 .reason = "a checkpoint file was replaced after it was read",
                                 .file = extent.file});
  }
  return ReadExactly(f->fd.get(), extent.offset + offset, out, extent.file);
}

std::optional<std::string_view> FlattenedArrayParent(std::string_view key) {
  const auto dot = key.rfind('.');
  if (dot == std::string_view::npos || dot == 0 || dot + 1 >= key.size() ||
      !std::ranges::all_of(key.substr(dot + 1), [](char c) { return c >= '0' && c <= '9'; })) {
    return std::nullopt;
  }
  return key.substr(0, dot);
}

bool NoControlCharacters(std::string_view text) {
  for (std::size_t i = 0; i < text.size(); ++i) {
    const auto u = static_cast<unsigned char>(text[i]);
    if (u < 0x20 || u == 0x7F) {
      return false;
    }
    // C1's controls, U+0080 to U+009F (a terminal may take U+009B as CSI).
    if (u == 0xC2 && i + 1 < text.size()) {
      const auto next = static_cast<unsigned char>(text[i + 1]);
      if (next >= 0x80 && next <= 0x9F) {
        return false;
      }
    }
  }
  return true;
}

spec::Source SourceOf(const Checkpoint& checkpoint) {
  spec::Source s{.architecture = checkpoint.architecture, .container = checkpoint.container};
  s.tensors.reserve(checkpoint.tensors.size());
  for (const Tensor& t : checkpoint.tensors) {
    s.tensors.push_back({.name = t.name, .format = t.format, .part = t.part, .experts = t.experts});
  }
  return s;
}

std::vector<spec::SourceValue> ValuesOf(const Checkpoint& checkpoint) {
  std::vector<spec::SourceValue> out;
  for (const MetaEntry& e : checkpoint.metadata) {
    if (!spec::IsSourceKey(e.key)) {
      continue;
    }
    const auto add = [&](spec::ParamValue v) {
      out.push_back({.key = e.key, .value = std::move(v)});
    };
    if (const auto* i = std::get_if<std::int64_t>(&e.value)) {
      add(*i);
    } else if (const auto* d = std::get_if<double>(&e.value)) {
      add(*d);
    } else if (const auto* b = std::get_if<bool>(&e.value)) {
      add(*b);
    } else if (const auto* s = std::get_if<std::string>(&e.value)) {
      add(*s);
    } else if (const auto* is = std::get_if<std::vector<std::int64_t>>(&e.value); is != nullptr) {
      add(*is);
    } else if (const auto* ds = std::get_if<std::vector<double>>(&e.value); ds != nullptr) {
      add(*ds);
    }
  }
  return out;
}

bool HasStaticGidxOrder(std::span<const std::byte> bytes, std::uint64_t k, std::uint32_t group) {
  if (group == 0 || bytes.size() != k * sizeof(std::int32_t)) {
    return false;
  }
  for (std::uint64_t i = 0; i < k; ++i) {
    std::int32_t val = 0;
    std::memcpy(&val, bytes.data() + (i * sizeof(std::int32_t)), sizeof(std::int32_t));
    if (std::cmp_not_equal(val, i / group)) {
      return false;
    }
  }
  return true;
}

std::optional<std::vector<std::uint32_t>> GidxInputOrder(std::span<const std::byte> bytes,
                                                         std::uint64_t k, std::uint32_t group) {
  if (group == 0 || k == 0 || k % group != 0 || k > std::numeric_limits<std::uint32_t>::max() ||
      bytes.size() != k * sizeof(std::int32_t)) {
    return std::nullopt;
  }
  const std::uint64_t groups = k / group;
  // A counting sort: each group's next free position, in column order.
  std::vector<std::uint64_t> next(static_cast<std::size_t>(groups), 0);
  for (std::uint64_t i = 0; i < k; ++i) {
    std::int32_t g = 0;
    std::memcpy(&g, bytes.data() + (i * sizeof(std::int32_t)), sizeof(std::int32_t));
    if (g < 0 || std::cmp_greater_equal(g, groups) || next[static_cast<std::size_t>(g)] == group) {
      return std::nullopt;
    }
    ++next[static_cast<std::size_t>(g)];
  }
  for (std::uint64_t g = 0; g < groups; ++g) next[static_cast<std::size_t>(g)] = g * group;
  std::vector<std::uint32_t> order(static_cast<std::size_t>(k));
  for (std::uint64_t i = 0; i < k; ++i) {
    std::int32_t g = 0;
    std::memcpy(&g, bytes.data() + (i * sizeof(std::int32_t)), sizeof(std::int32_t));
    order[static_cast<std::size_t>(next[static_cast<std::size_t>(g)]++)] =
        static_cast<std::uint32_t>(i);
  }
  return order;
}

}  // namespace llmp::import
