// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "import/readers/gguf.h"

#include <sys/types.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "base/gguf.h"
#include "base/json.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "import/checkpoint.h"
#include "import/error.h"
#include "import/files.h"
#include "import/readers/safetensors.h"

namespace llmp::import {
namespace {

namespace gg = base::gguf;
namespace json = base::json;

constexpr std::string_view kAlignmentKey = "general.alignment";
constexpr std::string_view kArchitectureKey = "general.architecture";
constexpr std::string_view kSplitNo = "split.no";
constexpr std::string_view kSplitCount = "split.count";
constexpr std::string_view kSplitTensors = "split.tensors.count";

std::unexpected<Error> Fail(Rule rule, std::string_view reason, std::uint64_t file,
                            ItemKind kind = ItemKind::kNone, std::uint64_t item = kNoItem) {
  return std::unexpected(
      Error{.rule = rule, .reason = reason, .file = file, .kind = kind, .item = item});
}

std::optional<std::uint64_t> Add(std::uint64_t a, std::uint64_t b) {
  std::uint64_t out = 0;
  if (__builtin_add_overflow(a, b, &out)) {
    return std::nullopt;
  }
  return out;
}

std::optional<std::uint64_t> Mul(std::uint64_t a, std::uint64_t b) {
  std::uint64_t out = 0;
  if (__builtin_mul_overflow(a, b, &out)) {
    return std::nullopt;
  }
  return out;
}

// x rounded up to a power of two `a`.
std::optional<std::uint64_t> AlignUp(std::uint64_t x, std::uint64_t a) {
  const auto sum = Add(x, a - 1);
  if (!sum) {
    return std::nullopt;
  }
  return *sum & ~(a - 1);
}

constexpr std::uint32_t kGgufTypeQ2_0 = 42;
constexpr std::uint32_t kGgufTypePq2_0 = 142;

// The encoding of each GGML type the format layer names.
std::optional<format::Encoding> EncodingOfGgmlType(std::uint32_t type) {
  if (type == kGgufTypePq2_0) {
    return format::Encoding::kPq2_0;
  }
  for (const format::EncodingInfo& info : format::Encodings()) {
    if (info.ggml && info.ggml->type == type) {
      return info.id;
    }
  }
  return std::nullopt;
}

gg::Limits HeaderLimits() {
  return {.max_keys = kMaxMetadata,
          .max_tensors = kMaxTensors,
          .max_key_bytes = kMaxKeyBytes,
          .max_name_bytes = kMaxNameBytes,
          .max_string_bytes = kMaxGgufString,
          .max_array_elements = kMaxGgufArray};
}

Error FromHeader(const gg::Error& e, std::uint64_t file) {
  Rule rule = Rule::kContainer;
  if (e.fault == gg::Fault::kBounds) {
    rule = Rule::kBounds;
  }
  return {
      .rule = rule, .reason = e.reason, .file = file, .kind = ItemKind::kByte, .item = e.offset};
}

// What one read of a checkpoint may still take, across its split files:
// header bytes read, metadata kept (Cost), tensors.
struct Budget {
  std::uint64_t header = kMaxGgufHeaderBytes;
  std::uint64_t metadata = kMaxGgufMetadataBytes;
  std::uint64_t tensors = kMaxTensors;
};

// What a key's value costs to keep, at least: its key and value bytes, a
// string's or list element's own storage, eight bytes a number.
std::uint64_t Cost(const gg::KeyValue& kv) {
  constexpr std::uint64_t kEntry = 64;
  constexpr std::uint64_t kString = 32;
  std::uint64_t cost = kEntry + kv.key.size();
  if (kv.type == gg::Type::kString) {
    cost += kv.payload.size();
  } else if (kv.type == gg::Type::kArray) {
    // The count is below the array cap and the payload below the header's.
    cost +=
        kv.element == gg::Type::kString ? kv.payload.size() + (kv.count * kString) : kv.count * 8;
  }
  return cost;
}

// A key's value as metadata.
MetaValue ValueOf(const gg::KeyValue& kv) {
  if (kv.type == gg::Type::kString) {
    return std::string(gg::String(kv));
  }
  if (kv.type == gg::Type::kBool) {
    return gg::ScalarBits(kv) != 0;
  }
  if (gg::IsFloat(kv.type)) {
    return gg::FloatValue(kv.type, gg::ScalarBits(kv));
  }
  if (kv.type != gg::Type::kArray) {
    const auto v = gg::SignedValue(kv.type, gg::ScalarBits(kv));
    return v ? MetaValue(*v) : MetaValue();
  }
  if (kv.element == gg::Type::kString) {
    std::vector<std::string> strings;
    strings.reserve(static_cast<std::size_t>(kv.count));
    gg::ForEachString(kv, [&](std::string_view s) { strings.emplace_back(s); });
    return strings;
  }
  if (gg::IsFloat(kv.element)) {
    std::vector<double> reals;
    reals.reserve(static_cast<std::size_t>(kv.count));
    for (std::uint64_t i = 0; i < kv.count; ++i) {
      reals.push_back(gg::FloatValue(kv.element, gg::ElementBits(kv, i)));
    }
    return reals;
  }
  std::vector<std::int64_t> integers;
  integers.reserve(static_cast<std::size_t>(kv.count));
  for (std::uint64_t i = 0; i < kv.count; ++i) {
    const auto v = gg::SignedValue(kv.element, gg::ElementBits(kv, i));
    if (!v) {
      return {};
    }
    integers.push_back(*v);
  }
  return integers;
}

// Equal values, reals compared by their bits (so a NaN equals itself).
bool SameValue(const MetaValue& a, const MetaValue& b) {
  if (a.index() != b.index()) {
    return false;
  }
  if (const auto* x = std::get_if<double>(&a)) {
    return std::bit_cast<std::uint64_t>(*x) == std::bit_cast<std::uint64_t>(std::get<double>(b));
  }
  if (const auto* xs = std::get_if<std::vector<double>>(&a)) {
    const auto& ys = std::get<std::vector<double>>(b);
    return std::ranges::equal(*xs, ys, [](double x, double y) {
      return std::bit_cast<std::uint64_t>(x) == std::bit_cast<std::uint64_t>(y);
    });
  }
  return a == b;
}

// Whether a name has a component ending in "_exps" (llama.cpp's routed
// expert tensors).
bool ExpertName(std::string_view name) {
  std::size_t start = 0;
  while (start <= name.size()) {
    const std::size_t dot = name.find('.', start);
    const std::string_view part =
        name.substr(start, dot == std::string_view::npos ? std::string_view::npos : dot - start);
    if (part.ends_with("_exps")) {
      return true;
    }
    if (dot == std::string_view::npos) {
      break;
    }
    start = dot + 1;
  }
  return false;
}

// NOLINTBEGIN(readability-redundant-member-init)
struct Split {
  std::uint64_t no = 0;
  std::uint64_t count = 1;
  std::optional<std::uint64_t> tensors{};
};

// One file, interpreted.
struct File {
  std::vector<Tensor> tensors{};
  std::vector<SkippedTensor> skipped{};
  std::map<std::string, MetaValue, std::less<>> metadata;
  std::optional<Split> split{};
};
// NOLINTEND(readability-redundant-member-init)

// A split key's count (gguf-split writes split.no and split.count u16 and
// split.tensors.count i32; any integer type is the same count).
std::expected<std::uint64_t, Error> SplitValue(const gg::KeyValue& kv, std::uint64_t file,
                                               std::uint64_t index) {
  if (!gg::IsInteger(kv.type)) {
    return Fail(Rule::kShards, "a split key that is not an integer", file, ItemKind::kKey, index);
  }
  const auto v = gg::SignedValue(kv.type, gg::ScalarBits(kv));
  if (!v || *v < 0) {
    return Fail(Rule::kShards, "a negative split count", file, ItemKind::kKey, index);
  }
  return static_cast<std::uint64_t>(*v);
}

// The header's file, of `size` bytes, as tensors and metadata.
std::expected<File, Error> Interpret(const gg::Header& header, std::uint64_t size,
                                     std::uint32_t file, Budget& budget) {
  File out;
  if (header.tensors.size() > budget.tensors) {
    return Fail(Rule::kBounds, "more tensors than the reader's cap", file);
  }
  budget.tensors -= header.tensors.size();
  std::uint64_t alignment = gg::kDefaultAlignment;
  std::optional<std::uint64_t> split_no;
  std::optional<std::uint64_t> split_count;
  std::optional<std::uint64_t> split_tensors;
  for (std::size_t k = 0; k < header.metadata.size(); ++k) {
    const gg::KeyValue& kv = header.metadata[k];
    if (kv.key == kAlignmentKey) {
      // gguf.cpp writes a u32; any integer type names the same alignment.
      const auto a = gg::IsInteger(kv.type) ? gg::SignedValue(kv.type, gg::ScalarBits(kv))
                                            : std::optional<std::int64_t>();
      if (!a || *a <= 0 || *a > kMaxGgufAlignment ||
          !std::has_single_bit(static_cast<std::uint64_t>(*a))) {
        return Fail(Rule::kContainer, "general.alignment is not a power of two up to 2^31", file,
                    ItemKind::kKey, k);
      }
      alignment = static_cast<std::uint64_t>(*a);
    } else if (kv.key == kArchitectureKey) {
      if (kv.type != gg::Type::kString || kv.payload.empty() ||
          kv.payload.size() > kMaxArchitecture || json::FirstInvalidUtf8(gg::String(kv)) ||
          !NoControlCharacters(gg::String(kv))) {
        return Fail(Rule::kContainer, "general.architecture is not UTF-8 text of 1 to 200 bytes",
                    file, ItemKind::kKey, k);
      }
    } else if (kv.key == kSplitNo || kv.key == kSplitCount || kv.key == kSplitTensors) {
      auto v = SplitValue(kv, file, k);
      if (!v) {
        return std::unexpected(v.error());
      }
      if (kv.key == kSplitNo) {
        split_no = *v;
      } else if (kv.key == kSplitCount) {
        split_count = *v;
      } else {
        split_tensors = *v;
      }
    }
    if (Cost(kv) > budget.metadata) {
      return Fail(Rule::kBounds, "more metadata than the reader's cap", file, ItemKind::kKey, k);
    }
    budget.metadata -= Cost(kv);
    auto [it, inserted] = out.metadata.emplace(std::string(kv.key), ValueOf(kv));
    // Unsloth aligns each shard independently for reflink staging. Only
    // whitespace padding is shard-local, never model metadata.
    if (inserted && kv.key == "unsloth.reflink_pad") {
      const auto* pad = std::get_if<std::string>(&it->second);
      if (pad && pad->find_first_not_of(' ') == std::string::npos) {
        out.metadata.erase(it);
        continue;
      }
    }
    if (!inserted) {
      return Fail(Rule::kContainer, "duplicate metadata key", file, ItemKind::kKey, k);
    }
  }
  if (split_count || split_no || split_tensors) {
    out.split = Split{
        .no = split_no.value_or(0), .count = split_count.value_or(1), .tensors = split_tensors};
    if (out.split->count == 0 || out.split->no >= out.split->count) {
      return Fail(Rule::kShards, "a split number outside its count", file);
    }
  }

  const auto data = AlignUp(header.end, alignment);
  if (!data) {
    return Fail(Rule::kBounds, "a data section beyond 64-bit offsets", file);
  }
  // Disambiguate GGUF type 42 across all type-42 tensors in the file:
  // upstream Q2_0 uses 64-element / 18-byte blocks, while legacy PrismML
  // Ternary-Bonsai checkpoints store 128-element / 34-byte PQ2_0 blocks under
  // type ID 42.
  format::Encoding type_42_encoding = format::Encoding::kQ2_0;
  const bool has_type_42 = std::ranges::any_of(
      header.tensors, [](const gg::TensorInfo& info) { return info.type == kGgufTypeQ2_0; });
  if (has_type_42) {
    struct OffsetEntry {
      std::uint64_t start = 0;
      std::size_t index = 0;
    };
    std::vector<OffsetEntry> order;
    order.reserve(header.tensors.size());
    bool offsets_valid = true;
    for (std::size_t i = 0; i < header.tensors.size(); ++i) {
      const gg::TensorInfo& info = header.tensors[i];
      if (info.dims == 0 || info.dims > format::kMaxDims) {
        offsets_valid = false;
        break;
      }
      const std::span<const std::uint64_t> dims(info.ne.data(), info.dims);
      if (std::ranges::contains(dims, std::uint64_t{0})) {
        continue;
      }
      const auto start = Add(*data, info.offset);
      if (!start || *start > size) {
        offsets_valid = false;
        break;
      }
      order.push_back({.start = *start, .index = i});
    }
    if (offsets_valid) {
      std::ranges::stable_sort(order, {}, &OffsetEntry::start);
      const format::BlockStruct q2_block = *format::BlockStructOf(format::Encoding::kQ2_0);
      const format::BlockStruct pq2_block = *format::BlockStructOf(format::Encoding::kPq2_0);
      bool saw_q2 = false;
      bool saw_pq2 = false;
      std::optional<std::size_t> ambiguous_tensor;
      for (std::size_t pos = 0; pos < order.size(); ++pos) {
        const std::size_t i = order[pos].index;
        const gg::TensorInfo& info = header.tensors[i];
        if (info.type != kGgufTypeQ2_0) {
          continue;
        }
        const std::uint64_t k = info.ne[0];
        if (k % q2_block.elements != 0) {
          break;
        }
        std::uint64_t rows = 1;
        bool overflow = false;
        for (std::uint32_t d = 1; d < info.dims; ++d) {
          overflow = overflow || __builtin_mul_overflow(rows, info.ne[d], &rows);
        }
        std::uint64_t q2_bytes = 0;
        overflow = overflow ||
                   __builtin_mul_overflow(k / q2_block.elements,
                                          static_cast<std::uint64_t>(q2_block.bytes), &q2_bytes) ||
                   __builtin_mul_overflow(q2_bytes, rows, &q2_bytes);
        std::uint64_t pq2_bytes = 0;
        if (k % pq2_block.elements == 0) {
          overflow =
              overflow ||
              __builtin_mul_overflow(k / pq2_block.elements,
                                     static_cast<std::uint64_t>(pq2_block.bytes), &pq2_bytes) ||
              __builtin_mul_overflow(pq2_bytes, rows, &pq2_bytes);
        }
        if (overflow) {
          break;
        }
        const std::uint64_t start = order[pos].start;
        const std::uint64_t limit = (pos + 1 < order.size()) ? order[pos + 1].start : size;
        const std::uint64_t min_bytes = (k % pq2_block.elements == 0) ? pq2_bytes : q2_bytes;
        const auto min_end = Add(start, min_bytes);
        if (!min_end || *min_end > limit) {
          // Truncated or overlapping tensor: let the main loop report kContainer/kBounds.
          saw_q2 = false;
          saw_pq2 = false;
          ambiguous_tensor.reset();
          break;
        }
        const auto q2_end = Add(start, q2_bytes);
        const auto q2_aligned = q2_end ? AlignUp(*q2_end, alignment) : std::nullopt;
        const bool matches_q2 = q2_end && *q2_end <= limit &&
                                (limit == *q2_end || (q2_aligned && limit == *q2_aligned));
        bool matches_pq2 = false;
        std::optional<std::uint64_t> pq2_end;
        if (k % pq2_block.elements == 0) {
          pq2_end = Add(start, pq2_bytes);
          const auto pq2_aligned = pq2_end ? AlignUp(*pq2_end, alignment) : std::nullopt;
          matches_pq2 = pq2_end && *pq2_end <= limit &&
                        (limit == *pq2_end || (pq2_aligned && limit == *pq2_aligned));
        }
        if (matches_q2 && !matches_pq2) {
          saw_q2 = true;
        } else if (matches_pq2 && !matches_q2) {
          saw_pq2 = true;
        } else if (matches_q2 && matches_pq2) {
          if (!ambiguous_tensor) {
            ambiguous_tensor = i;
          }
        } else if (pos + 1 == order.size()) {
          if (k % pq2_block.elements == 0 && pq2_end && *pq2_end <= limit &&
              (!q2_end || *q2_end > limit)) {
            saw_pq2 = true;
          } else if (k % pq2_block.elements != 0 && q2_end && *q2_end <= limit) {
            saw_q2 = true;
          } else if (!ambiguous_tensor) {
            ambiguous_tensor = i;
          }
        } else {
          return Fail(Rule::kQuantization, "ambiguous GGUF Q2_0 / PQ2_0 tensor byte span", file,
                      ItemKind::kTensor, i);
        }
        if (saw_q2 && saw_pq2) {
          return Fail(Rule::kQuantization,
                      "mixed GGUF Q2_0 and PQ2_0 tensor byte spans in one file", file,
                      ItemKind::kTensor, i);
        }
      }
      if (!saw_q2 && !saw_pq2 && ambiguous_tensor.has_value()) {
        return Fail(Rule::kQuantization, "ambiguous GGUF Q2_0 / PQ2_0 tensor byte span", file,
                    ItemKind::kTensor, *ambiguous_tensor);
      }
      if (saw_pq2 && !saw_q2) {
        type_42_encoding = format::Encoding::kPq2_0;
      }
    }
  }
  // Where each tensor's bytes lie: inside the file, and no two overlapping.
  // gguf.cpp also packs them in info order at the alignment, and ignores
  // bytes after the last; any placement that meets the first two rules
  // describes its tensors as well, so only those are required.
  struct Span {
    std::uint64_t start = 0;
    std::uint64_t end = 0;
    std::size_t tensor = 0;
  };
  std::vector<Span> spans;
  spans.reserve(header.tensors.size());
  out.tensors.reserve(header.tensors.size());
  for (std::size_t i = 0; i < header.tensors.size(); ++i) {
    const gg::TensorInfo& info = header.tensors[i];
    const auto encoding = info.type == kGgufTypeQ2_0 ? std::optional(type_42_encoding)
                                                     : EncodingOfGgmlType(info.type);
    if (!encoding) {
      return Fail(Rule::kUnsupported, "a GGML type the format layer does not name", file,
                  ItemKind::kTensor, i);
    }
    if (!NoControlCharacters(info.name)) {
      return Fail(Rule::kContainer, "a tensor name with control characters", file,
                  ItemKind::kTensor, i);
    }
    Tensor t{.name = std::string(info.name)};
    t.dims.assign(info.ne.begin(), info.ne.begin() + info.dims);
    if (std::ranges::contains(t.dims, std::uint64_t{0})) {
      const auto at = Add(*data, info.offset);
      if (!at || *at > size)
        return Fail(Rule::kContainer, "empty tensor offset past file", file, ItemKind::kTensor, i);
      out.skipped.push_back({.name = t.name, .file = file, .reason = "zero-element tensor"});
      continue;
    }
    const format::EncodingInfo& e = format::Info(*encoding);
    t.dtype = e.name;
    t.format.encoding = *encoding;
    if (!e.quantized) {
      t.format.layout = format::Layout::kDense;
    } else if (*encoding == format::Encoding::kNvfp4) {
      t.format.layout = format::Layout::kGgmlNvfp4Blocks;
    } else {
      t.format.layout = format::Layout::kGgmlBlocks;
    }
    const auto shape = format::ShapeOf(t.dims);  // at most four dimensions (base/gguf.h)
    if (!shape) {
      return Fail(Rule::kContainer, "a tensor of more than four dimensions", file,
                  ItemKind::kTensor, i);
    }
    t.format.shape = *shape;
    const auto parts = format::PartsOf(t.format);
    if (!parts) {
      if (parts.error() == format::FormatError::kOverflow) {
        return Fail(Rule::kBounds, "a tensor beyond 64-bit sizes", file, ItemKind::kTensor, i);
      }
      return Fail(Rule::kContainer, "a tensor's rows are not whole blocks of its type", file,
                  ItemKind::kTensor, i);
    }
    const std::uint64_t bytes = (*parts)[0].bytes;
    const auto start = Add(*data, info.offset);
    const auto end = start ? Add(*start, bytes) : start;
    if (!end) {
      return Fail(Rule::kBounds, "a tensor beyond 64-bit offsets", file, ItemKind::kTensor, i);
    }
    if (*end > size) {
      return Fail(Rule::kContainer, "a tensor's data past the end of its file", file,
                  ItemKind::kTensor, i);
    }
    spans.push_back({.start = *start, .end = *end, .tensor = i});
    t.extent = {.file = file, .offset = *start, .bytes = bytes};
    t.experts = info.dims == 3 && ExpertName(t.name);
    out.tensors.push_back(std::move(t));
  }
  std::ranges::stable_sort(spans, {}, &Span::start);
  for (std::size_t i = 1; i < spans.size(); ++i) {
    if (spans[i].start < spans[i - 1].end) {
      return Fail(Rule::kContainer, "two tensors' data overlap", file, ItemKind::kTensor,
                  spans[i].tensor);
    }
  }
  return out;
}

// Reads the file's header in growing prefixes, within what the budget
// leaves of the header bytes, and interprets it.
std::expected<File, Error> ReadFile(OpenFile& f, std::uint32_t file, Budget& budget) {
  const std::uint64_t cap = std::min(f.bytes, budget.header);
  std::vector<std::byte> buffer;
  std::uint64_t have = 0;
  std::uint64_t want = std::min(cap, kGgufFirstRead);
  while (true) {
    buffer.resize(static_cast<std::size_t>(want));
    if (auto ok = ReadExactly(f.fd.get(), have, std::span(buffer).subspan(have), file); !ok) {
      return std::unexpected(ok.error());
    }
    have = want;
    auto header = gg::Parse(buffer, HeaderLimits());
    if (header) {
      budget.header -= header->end;  // within `cap`
      f.parsed = {header->end,
                  base::Sha256().Update(std::span(buffer).first(header->end)).Finish()};
      return Interpret(*header, f.bytes, file, budget);
    }
    if (header.error().fault != gg::Fault::kTruncated || have == f.bytes) {
      return std::unexpected(FromHeader(header.error(), file));
    }
    if (have == cap) {
      return Fail(Rule::kBounds, "GGUF headers beyond the reader's cap", file);
    }
    want = std::min(cap, have * 4);
  }
}

// The checkpoint of interpreted files: their tensors in order, every name
// once, and their metadata merged into the first's.
std::expected<Checkpoint, Error> Assemble(
    std::vector<File> files,
    std::optional<std::string_view> configured_architecture = std::nullopt) {
  Checkpoint c{.container = "gguf"};
  auto& meta = files.front().metadata;
  const auto arch = meta.find(kArchitectureKey);
  if (arch == meta.end() && !configured_architecture) {
    return Fail(Rule::kContainer, "no general.architecture", 0);
  }
  if (arch != meta.end() && configured_architecture) {
    if (std::get<std::string>(arch->second) != *configured_architecture) {
      return Fail(Rule::kConfig,
                  "GGUF general.architecture conflicts with config.json architecture", 0);
    }
    c.architecture = std::get<std::string>(arch->second);
  } else if (arch == meta.end() && configured_architecture) {
    c.architecture = std::string(*configured_architecture);
  } else {
    c.architecture = std::get<std::string>(arch->second);
  }
  std::size_t total = 0;
  for (const File& f : files) {
    total += f.tensors.size() + f.skipped.size();
  }
  if (total > kMaxTensors) {
    return Fail(Rule::kBounds, "more tensors than the reader's cap", kNoItem);
  }
  std::set<std::string_view> names;
  for (std::size_t i = 1; i < files.size(); ++i) {
    for (auto& [key, value] : files[i].metadata) {
      if (key.starts_with("split.")) {
        continue;
      }
      const auto found = meta.find(key);
      if (found == meta.end()) {
        if (meta.size() >= kMaxMetadata) {
          return Fail(Rule::kBounds, "more metadata keys than the reader's cap", i);
        }
        meta.emplace(key, std::move(value));
      } else if (!SameValue(found->second, value)) {
        return Fail(Rule::kShards, "split files disagree on a key's value", i);
      }
    }
  }
  c.tensors.reserve(total);
  for (std::size_t i = 0; i < files.size(); ++i) {
    for (const auto& skipped : files[i].skipped)
      if (!names.insert(skipped.name).second)
        return Fail(Rule::kShards, "duplicate skipped tensor", skipped.file);
    for (std::size_t t = 0; t < files[i].tensors.size(); ++t) {
      if (!names.insert(files[i].tensors[t].name).second) {
        return Fail(Rule::kShards, "a tensor name in two split files", i, ItemKind::kTensor, t);
      }
    }
  }
  for (File& f : files) {
    std::ranges::move(f.skipped, std::back_inserter(c.skipped_tensors));
    std::ranges::move(f.tensors, std::back_inserter(c.tensors));
  }
  // Split llama.cpp's fused row-contiguous qwen4exp projections into their
  // canonical pairs by exact byte-offset slicing (zero repacking; preserves
  // source encoding per D-108).
  if (c.architecture == "qwen4exp") {
    const auto meta_u64 = [&](std::string_view suffix) -> std::optional<std::uint64_t> {
      const auto it = meta.find("qwen4exp." + std::string(suffix));
      if (it == meta.end()) return std::nullopt;
      if (const auto* v = std::get_if<std::int64_t>(&it->second); v && *v > 0) {
        return static_cast<std::uint64_t>(*v);
      }
      return std::nullopt;
    };
    const auto k_heads = meta_u64("ssm.group_count");
    const auto v_heads = meta_u64("ssm.time_step_rank");
    const auto state_size = meta_u64("ssm.state_size");
    const auto inner_size = meta_u64("ssm.inner_size");
    const auto hc_rank = meta_u64("hyper_connection.low_rank");
    const auto hc_count = meta_u64("hyper_connection.count");
    const auto has_fused = std::ranges::any_of(c.tensors, [](const Tensor& t) {
      return t.name.ends_with(".attn_qkv_gate.weight") ||
             t.name.ends_with(".ssm_beta_alpha.weight") ||
             t.name.ends_with(".hc_attn_down_inject.weight") ||
             t.name.ends_with(".hc_ffn_down_inject.weight");
    });
    if (has_fused) {
      std::set<std::string, std::less<>> existing_names;
      for (const Tensor& t : c.tensors) existing_names.insert(t.name);
      for (const SkippedTensor& s : c.skipped_tensors) existing_names.insert(s.name);
      std::optional<std::uint64_t> qkv_rows;
      if (k_heads && state_size && inner_size) {
        if (const auto ks = Mul(*k_heads, *state_size)) {
          if (const auto qk = Mul(2U, *ks)) {
            qkv_rows = Add(*qk, *inner_size);
          }
        }
      }
      struct SplitSpec {
        std::string_view suffix;
        std::string_view first_suffix;
        std::string_view second_suffix;
        std::optional<std::uint64_t> first_rows;
        std::optional<std::uint64_t> second_rows;
      };
      const std::array<SplitSpec, 4> specs{{
          {".attn_qkv_gate.weight", ".attn_qkv.weight", ".attn_gate.weight", qkv_rows, inner_size},
          {".ssm_beta_alpha.weight", ".ssm_beta.weight", ".ssm_alpha.weight", v_heads, v_heads},
          {".hc_attn_down_inject.weight", ".hc_attn_down.weight", ".hc_attn_inject.weight", hc_rank,
           hc_count},
          {".hc_ffn_down_inject.weight", ".hc_ffn_down.weight", ".hc_ffn_inject.weight", hc_rank,
           hc_count},
      }};
      std::vector<Tensor> expanded;
      expanded.reserve(c.tensors.size() + 128);
      for (std::size_t ti = 0; ti < c.tensors.size(); ++ti) {
        Tensor& t = c.tensors[ti];
        bool matched = false;
        for (const SplitSpec& sp : specs) {
          if (!t.name.ends_with(sp.suffix) || t.name.size() <= sp.suffix.size()) continue;
          matched = true;
          const auto rb = format::RowBytes(t.format, t.part);
          const auto total_rows = (sp.first_rows && sp.second_rows)
                                      ? Add(*sp.first_rows, *sp.second_rows)
                                      : std::nullopt;
          const auto first_bytes = (sp.first_rows && rb) ? Mul(*sp.first_rows, *rb) : std::nullopt;
          const auto second_bytes =
              (sp.second_rows && rb) ? Mul(*sp.second_rows, *rb) : std::nullopt;
          const auto total_bytes =
              (first_bytes && second_bytes) ? Add(*first_bytes, *second_bytes) : std::nullopt;
          const auto second_offset =
              first_bytes ? Add(t.extent.offset, *first_bytes) : std::nullopt;
          if (!total_rows || !total_bytes || !second_offset || t.format.shape.rank != 2 ||
              t.format.shape.ne[1] != *total_rows || t.extent.bytes != *total_bytes) {
            return Fail(Rule::kContainer,
                        "fused qwen4exp GGUF tensor disagrees with its declared split dimensions",
                        t.extent.file, ItemKind::kTensor, ti);
          }
          const std::string prefix = t.name.substr(0, t.name.size() - sp.suffix.size());
          const std::string name_a = prefix + std::string(sp.first_suffix);
          const std::string name_b = prefix + std::string(sp.second_suffix);
          if (existing_names.contains(name_a) || existing_names.contains(name_b)) {
            return Fail(Rule::kContainer,
                        "fused qwen4exp GGUF tensor conflicts with an existing split tensor",
                        t.extent.file, ItemKind::kTensor, ti);
          }
          existing_names.insert(name_a);
          existing_names.insert(name_b);
          Tensor a = t;
          a.name = name_a;
          a.format.shape.ne[1] = *sp.first_rows;
          if (a.dims.size() >= 2) a.dims[1] = *sp.first_rows;
          a.extent.bytes = *first_bytes;
          Tensor b = t;
          b.name = name_b;
          b.format.shape.ne[1] = *sp.second_rows;
          if (b.dims.size() >= 2) b.dims[1] = *sp.second_rows;
          b.extent.offset = *second_offset;
          b.extent.bytes = *second_bytes;
          expanded.push_back(std::move(a));
          expanded.push_back(std::move(b));
          break;
        }
        if (!matched) expanded.push_back(std::move(t));
      }
      if (expanded.size() + c.skipped_tensors.size() > kMaxTensors) {
        return Fail(Rule::kBounds, "more tensors than the reader's cap", kNoItem);
      }
      const std::size_t added = expanded.size() - c.tensors.size();
      if (added != 0) {
        if (auto it = meta.find("split.tensors.count"); it != meta.end()) {
          if (auto* v = std::get_if<std::int64_t>(&it->second); v != nullptr) {
            *v += static_cast<std::int64_t>(added);
          }
        }
      }
      c.tensors = std::move(expanded);
    }
  }
  // Pair GGUF GGML_TYPE_NVFP4 2D matrices (`<stem>.weight`) with their
  // companion per-tensor F32 global scale (`<stem>.scale`, 1 element), as
  // emitted by NVIDIA's Nemotron-3.5-Bolt GGUF exporter.
  {
    std::map<std::string, std::size_t, std::less<>> by_name;
    for (std::size_t i = 0; i < c.tensors.size(); ++i) {
      by_name.emplace(c.tensors[i].name, i);
    }
    constexpr std::string_view kWeight = ".weight";
    for (std::size_t i = 0; i < c.tensors.size(); ++i) {
      Tensor& w = c.tensors[i];
      if (w.format.encoding != format::Encoding::kNvfp4 ||
          w.format.layout != format::Layout::kGgmlNvfp4Blocks || w.dims.size() != 2 ||
          w.name.size() <= kWeight.size() || !w.name.ends_with(kWeight)) {
        continue;
      }
      const std::string stem = w.name.substr(0, w.name.size() - kWeight.size());
      const auto it = by_name.find(stem + ".scale");
      if (it == by_name.end()) continue;
      Tensor& s = c.tensors[it->second];
      if (s.format.encoding != format::Encoding::kF32 || s.dims.size() != 1 || s.dims[0] != 1 ||
          s.extent.bytes != 4) {
        return Fail(Rule::kQuantization,
                    "GGUF NVFP4 companion .scale tensor must be a 1-element F32 scalar",
                    s.extent.file, ItemKind::kTensor, it->second);
      }
      const std::string canonical_scale = stem + ".weight_scale_2";
      if (by_name.contains(canonical_scale)) {
        return Fail(Rule::kContainer,
                    "GGUF NVFP4 companion .scale collides with existing .weight_scale_2 tensor",
                    s.extent.file, ItemKind::kTensor, it->second);
      }
      w.format.params.tensor_scale = true;
      w.part = format::PartRole::kData;
      s.name = canonical_scale;
      s.format = w.format;
      s.part = format::PartRole::kTensorScale;
      s.experts = false;
    }
  }
  // Remap NVIDIA's LiLiCorr GGUF exporter's trailing `blk.<B+k>.*` corrector
  // layers (k=0..L-1) and `blk.<B+L>.*` feature MLP onto their canonical
  // `lilicorr.*` tensor names so they never collide with trunk `blk.{layer}.*`.
  if (c.architecture == "dflash") {
    const auto bc_it = meta.find("dflash.block_count");
    const auto lc_it = meta.find("lilicorr.num_layers");
    const auto* bc = bc_it != meta.end() ? std::get_if<std::int64_t>(&bc_it->second) : nullptr;
    const auto* lc = lc_it != meta.end() ? std::get_if<std::int64_t>(&lc_it->second) : nullptr;
    if (bc != nullptr && *bc > 0 && lc != nullptr && *lc > 0) {
      if (*lc > std::numeric_limits<std::int64_t>::max() - *bc) {
        return Fail(Rule::kContainer,
                    "LiLiCorr GGUF block_count + lilicorr.num_layers overflows int64", 0);
      }
      const std::int64_t feat_blk = *bc + *lc;
      std::set<std::string, std::less<>> tensor_names;
      for (const Tensor& t : c.tensors) {
        tensor_names.insert(t.name);
      }
      static constexpr std::array<std::pair<std::string_view, std::string_view>, 11> kLayerMap{{
          {"attn_norm.weight", "attn_norm.weight"},
          {"attn_output.weight", "attn.out_proj.weight"},
          {"attn_output.weight_scale_2", "attn.out_proj.weight_scale_2"},
          {"attn_output.bias", "attn.out_proj.bias"},
          {"ffn_norm.weight", "mlp_norm.weight"},
          {"ffn_up.weight", "mlp.up_proj.weight"},
          {"ffn_up.weight_scale_2", "mlp.up_proj.weight_scale_2"},
          {"ffn_up.bias", "mlp.up_proj.bias"},
          {"ffn_down.weight", "mlp.down_proj.weight"},
          {"ffn_down.weight_scale_2", "mlp.down_proj.weight_scale_2"},
          {"ffn_down.bias", "mlp.down_proj.bias"},
      }};
      static constexpr std::array<std::pair<std::string_view, std::string_view>, 6> kFeatMap{{
          {"ffn_norm.weight", "lilicorr.feature_norm.weight"},
          {"ffn_norm.bias", "lilicorr.feature_norm.bias"},
          {"ffn_up.weight", "lilicorr.feature_mlp.up_proj.weight"},
          {"ffn_up.bias", "lilicorr.feature_mlp.up_proj.bias"},
          {"ffn_down.weight", "lilicorr.feature_mlp.down_proj.weight"},
          {"ffn_down.bias", "lilicorr.feature_mlp.down_proj.bias"},
      }};
      for (std::size_t i = 0; i < c.tensors.size(); ++i) {
        Tensor& t = c.tensors[i];
        if (!t.name.starts_with("blk.")) continue;
        const std::size_t dot = t.name.find('.', 4);
        if (dot == std::string::npos) continue;
        std::int64_t blk = -1;
        const auto [ptr, ec] = std::from_chars(t.name.data() + 4, t.name.data() + dot, blk);
        if (ec != std::errc{} || ptr != t.name.data() + dot || blk < *bc) continue;
        const std::string_view tail(t.name.data() + dot + 1, t.name.size() - dot - 1);
        std::string renamed;
        if (blk < feat_blk) {
          for (const auto& [src, dst] : kLayerMap) {
            if (tail == src) {
              renamed = std::format("lilicorr.layers.{}.{}", blk - *bc, dst);
              break;
            }
          }
        } else if (blk == feat_blk) {
          for (const auto& [src, dst] : kFeatMap) {
            if (tail == src) {
              renamed = std::string(dst);
              break;
            }
          }
        }
        if (!renamed.empty()) {
          if (tensor_names.contains(renamed)) {
            return Fail(Rule::kContainer,
                        "LiLiCorr GGUF trailing block remap collides with an existing tensor",
                        t.extent.file, ItemKind::kTensor, i);
          }
          tensor_names.erase(t.name);
          tensor_names.insert(renamed);
          t.name = std::move(renamed);
        }
      }
    }
  }
  c.metadata.reserve(meta.size());
  for (auto& [key, value] : meta) {
    c.metadata.push_back({.key = key, .value = std::move(value)});
  }
  // GGUF concatenates per-layer Engram rows in ple.layers order. Expose
  // disjoint source extents without decoding or copying the row payload.
  if (c.architecture == "deepseek41") {
    auto table = std::ranges::find(c.tensors, "per_layer_token_embd.weight", &Tensor::name);
    const auto list = [&](std::string_view key) {
      return std::get_if<std::vector<std::int64_t>>(c.FindValue(key));
    };
    const auto* layers = list("deepseek41.ple.layers");
    const auto* offsets = list("deepseek41.ple.head_offsets");
    const auto* sizes = list("deepseek41.ple.head_vocab_sizes");
    if (table == c.tensors.end() || table->dims.size() != 2 || !table->dims[1] || !layers ||
        layers->empty() || !offsets || !sizes || sizes->empty() ||
        sizes->size() != offsets->size() || sizes->size() % layers->size() != 0 ||
        layers->size() > kMaxTensors - c.tensors.size() - c.skipped_tensors.size() + 1 ||
        table->extent.bytes % table->dims[1] != 0)
      return Fail(Rule::kContainer, "invalid concatenated Engram table", 0);
    const auto heads = sizes->size() / layers->size();
    const auto row_bytes = table->extent.bytes / table->dims[1];
    std::uint64_t row = 0;
    std::vector<Tensor> slices;
    std::set<std::string, std::less<>> tensor_names;
    for (const auto& tensor : c.tensors) tensor_names.insert(tensor.name);
    for (std::size_t index = 0; index < layers->size(); ++index) {
      const auto start = row;
      for (std::size_t j = index * heads; j < (index + 1) * heads; ++j) {
        if (!std::cmp_equal((*offsets)[j], row) || (*sizes)[j] <= 0 ||
            std::cmp_greater((*sizes)[j], table->dims[1] - row))
          return Fail(Rule::kContainer, "Engram head range outside its row table", 0);
        row += static_cast<std::uint64_t>((*sizes)[j]);
      }
      Tensor slice = *table;
      slice.name = std::format("blk.{}.engram_table.weight", (*layers)[index]);
      if ((*layers)[index] < 0 || !tensor_names.insert(slice.name).second)
        return Fail(Rule::kContainer, "invalid or duplicate Engram layer", 0);
      slice.extent.offset += start * row_bytes;
      slice.extent.bytes = (row - start) * row_bytes;
      slice.dims[1] = slice.format.shape.ne[1] = row - start;
      slices.push_back(std::move(slice));
    }
    if (row != table->dims[1]) return Fail(Rule::kContainer, "unused rows in Engram table", 0);
    auto pos = c.tensors.erase(table);
    c.tensors.insert(pos, slices.begin(), slices.end());
    // Split header validation used the physical count. The normalized inventory counts slices.
    for (auto& entry : c.metadata)
      if (entry.key == kSplitTensors)
        entry.value = static_cast<std::int64_t>(c.tensors.size() + c.skipped_tensors.size());
  }
  return c;
}

std::string_view GgufExtension(std::string_view name) {
  if (name.size() > 5 && name.ends_with(".gguf")) return ".gguf";
  if (name.size() > 10 && name.ends_with(".gguf_file")) return ".gguf_file";
  return {};
}

std::string SplitName(std::string_view prefix, std::uint64_t no, std::uint64_t count,
                      std::string_view ext = ".gguf") {
  return std::format("{}-{:05}-of-{:05}{}", prefix, no, count, ext);
}

// NOLINTBEGIN(readability-redundant-member-init)
struct SplitFilename {
  std::string_view prefix{};
  std::string_view ext{};
  std::uint32_t no = 0;
  std::uint32_t count = 0;
};
// NOLINTEND(readability-redundant-member-init)

std::optional<SplitFilename> ParseSplitFilename(std::string_view name) {
  const std::string_view ext = GgufExtension(name);
  if (ext.empty()) return std::nullopt;
  name.remove_suffix(ext.size());
  const auto of = name.rfind("-of-");
  if (of == std::string_view::npos || of < 6 || name.size() - of != 9) return std::nullopt;
  const auto dash = of - 6;
  if (name[dash] != '-') return std::nullopt;
  const auto no_text = name.substr(dash + 1, 5);
  const auto count_text = name.substr(of + 4, 5);
  if (!std::ranges::all_of(no_text, [](char c) { return c >= '0' && c <= '9'; }) ||
      !std::ranges::all_of(count_text, [](char c) { return c >= '0' && c <= '9'; }))
    return std::nullopt;
  std::uint32_t no = 0;
  std::uint32_t count = 0;
  const auto [no_end, no_error] =
      std::from_chars(no_text.data(), no_text.data() + no_text.size(), no);
  const auto [count_end, count_error] =
      std::from_chars(count_text.data(), count_text.data() + count_text.size(), count);
  if (no_error != std::errc{} || count_error != std::errc{} ||
      no_end != no_text.data() + no_text.size() ||
      count_end != count_text.data() + count_text.size() || no == 0 || count == 0 || no > count)
    return std::nullopt;
  return SplitFilename{.prefix = name.substr(0, dash), .ext = ext, .no = no, .count = count};
}

struct ConfiguredGgufSelection {
  std::filesystem::path first;
  std::vector<std::string> files;
};

std::expected<ConfiguredGgufSelection, Error> SelectConfiguredGguf(
    const std::filesystem::path& directory) {
  std::error_code error;
  std::vector<std::string> gguf_names;
  bool competing_safetensors = false;
  std::size_t entries = 0;
  for (std::filesystem::directory_iterator it(directory, error), end; it != end;
       it.increment(error)) {
    if (error) return Fail(Rule::kIo, "cannot list a configured GGUF component directory", 0);
    if (++entries > artifact::kMaxDirectoryEntries)
      return Fail(Rule::kBounds,
                  "more entries in a configured GGUF directory than the reader's cap", 0);
    const auto name = it->path().filename().string();
    const bool is_gguf = !GgufExtension(name).empty();
    if (!is_gguf && !name.ends_with(".safetensors") && !name.ends_with(".safetensors.index.json"))
      continue;
    std::error_code type_error;
    if (!it->is_regular_file(type_error) || type_error)
      return Fail(Rule::kFileType, "a configured component weight candidate is not a regular file",
                  0);
    if (is_gguf) {
      if (gguf_names.size() == kMaxGgufSplits)
        return Fail(Rule::kBounds, "more configured GGUF files than the reader's split bound", 0);
      gguf_names.push_back(name);
    } else {
      competing_safetensors = true;
    }
  }
  if (error) return Fail(Rule::kIo, "cannot list a configured GGUF component directory", 0);
  if (competing_safetensors)
    return Fail(Rule::kShards, "a configured component has competing GGUF and safetensors weights",
                0);
  if (gguf_names.empty())
    return Fail(Rule::kFileType, "a configured component has no GGUF weight file", 0);
  std::ranges::sort(gguf_names);
  if (gguf_names.size() == 1) {
    const auto split = ParseSplitFilename(gguf_names.front());
    if (split && (split->no != 1 || split->count != 1))
      return Fail(Rule::kShards, "a split GGUF component is missing one or more files", 0);
    return ConfiguredGgufSelection{.first = directory / gguf_names.front(),
                                   .files = std::move(gguf_names)};
  }
  const auto first = ParseSplitFilename(gguf_names.front());
  if (!first || first->no != 1 || first->count != gguf_names.size())
    return Fail(Rule::kShards, "a configured component has ambiguous GGUF weight candidates", 0);
  for (std::uint32_t no = 1; no <= first->count; ++no) {
    const auto expected = SplitName(first->prefix, no, first->count, first->ext);
    if (gguf_names[no - 1] != expected)
      return Fail(Rule::kShards, "a configured component has competing GGUF split sets", 0);
  }
  return ConfiguredGgufSelection{.first = directory / gguf_names.front(),
                                 .files = std::move(gguf_names)};
}

bool ValidArchitecture(std::string_view name) {
  return !name.empty() && name.size() <= kMaxArchitecture &&
         !json::FirstInvalidUtf8(name).has_value() && NoControlCharacters(name);
}

std::expected<Checkpoint, Error> ReadGgufImpl(
    const std::filesystem::path& path,
    std::optional<std::string_view> configured_architecture = std::nullopt,
    std::span<const std::string> expected_files = {}) {
  std::vector<SourceFile> sources;
  Budget budget;
  // One file's header, its file open only while it is read.
  const auto read = [&](const std::filesystem::path& at, std::string name,
                        std::uint32_t index) -> std::expected<File, Error> {
    auto f = OpenCheckpointFile(at, index);
    if (!f) {
      return std::unexpected(f.error());
    }
    auto parsed = ReadFile(*f, index, budget);
    if (!parsed) return std::unexpected(parsed.error());
    sources.push_back({.name = std::move(name),
                       .path = f->path,
                       .bytes = f->bytes,
                       .device = f->device,
                       .inode = f->inode,
                       .parsed = f->parsed});
    return parsed;
  };
  std::vector<File> files;
  auto head = read(path, path.filename().string(), 0);
  if (!head) {
    return std::unexpected(head.error());
  }
  files.push_back(std::move(*head));
  const Split split =
      files[0].split.value_or(Split{.tensors = files[0].tensors.size() + files[0].skipped.size()});
  if (split.no != 0) {
    return Fail(Rule::kShards, "a split GGUF read from a file other than its first", 0);
  }
  if (split.count > kMaxGgufSplits) {
    return Fail(Rule::kBounds, "more split files than the reader's cap", 0);
  }
  if (split.count > 1) {
    const std::string name = sources[0].name;
    const std::string_view ext = GgufExtension(name);
    const std::string suffix = SplitName("", 1, split.count, ext.empty() ? ".gguf" : ext);
    if (ext.empty() || !name.ends_with(suffix) || name.size() == suffix.size()) {
      return Fail(Rule::kShards, "a split GGUF's first file is not named as its splits are", 0);
    }
    const std::string prefix = name.substr(0, name.size() - suffix.size());
    for (std::uint64_t i = 1; i < split.count; ++i) {
      const auto index = static_cast<std::uint32_t>(i);
      std::string sibling = SplitName(prefix, i + 1, split.count, ext);
      const std::filesystem::path at = path.parent_path() / sibling;
      auto file = read(at, std::move(sibling), index);
      if (!file) {
        return std::unexpected(file.error());
      }
      if (!file->split || file->split->no != i || file->split->count != split.count) {
        return Fail(Rule::kShards, "a split file's split.no or split.count is not its place's", i);
      }
      files.push_back(std::move(*file));
    }
  }
  if (!expected_files.empty()) {
    if (sources.size() != expected_files.size())
      return Fail(Rule::kShards,
                  "configured GGUF filename inventory differs from its declared split set", 0);
    for (std::size_t i = 0; i < expected_files.size(); ++i)
      if (sources[i].name != expected_files[i])
        return Fail(Rule::kShards,
                    "configured GGUF filename inventory differs from its declared split set", i);
  }
  std::uint64_t total = 0;
  for (const File& f : files) {
    total += f.tensors.size() + f.skipped.size();
  }
  // llama.cpp's loader does not need split.tensors.count; when given, it is
  // the tensors' count.
  if (split.tensors && *split.tensors != total) {
    return Fail(Rule::kShards, "split.tensors.count is not the split files' tensors", 0);
  }
  auto c = Assemble(std::move(files), configured_architecture);
  if (!c) {
    return std::unexpected(c.error());
  }
  if (sources.size() > 1) {
    struct PhysicalSpan {
      std::size_t physical = 0;
      std::uint64_t begin = 0;
      std::uint64_t end = 0;
      std::uint32_t file = 0;
      std::size_t tensor = 0;
    };
    std::vector<std::size_t> physical(sources.size());
    for (std::size_t i = 0; i < sources.size(); ++i) {
      physical[i] = i;
      for (std::size_t j = 0; j < i; ++j) {
        if ((!sources[i].path.empty() && sources[i].path == sources[j].path) ||
            (sources[i].inode != 0 && sources[i].device == sources[j].device &&
             sources[i].inode == sources[j].inode)) {
          physical[i] = physical[j];
          break;
        }
      }
    }
    std::vector<PhysicalSpan> spans;
    spans.reserve(c->tensors.size());
    for (std::size_t t = 0; t < c->tensors.size(); ++t) {
      const Extent& e = c->tensors[t].extent;
      spans.push_back({.physical = physical[e.file],
                       .begin = e.offset,
                       .end = e.offset + e.bytes,
                       .file = e.file,
                       .tensor = t});
    }
    std::ranges::stable_sort(spans, [](const PhysicalSpan& a, const PhysicalSpan& b) {
      return std::tie(a.physical, a.begin) < std::tie(b.physical, b.begin);
    });
    for (std::size_t i = 1; i < spans.size(); ++i) {
      if (spans[i].physical == spans[i - 1].physical && spans[i].begin < spans[i - 1].end) {
        return Fail(Rule::kContainer, "two tensors' data overlap", spans[i].file, ItemKind::kTensor,
                    spans[i].tensor);
      }
    }
  }
  c->files = std::move(sources);
  return c;
}

}  // namespace

std::expected<Checkpoint, Error> ReadGguf(const std::filesystem::path& path) {
  return ReadGgufImpl(path);
}

bool ClaimsConfiguredGgufDirectory(const std::filesystem::path& path) {
  std::error_code error;
  if (!std::filesystem::is_directory(path, error) || error ||
      !std::filesystem::exists(path / "config.json", error) || error)
    return false;
  std::size_t entries = 0;
  for (std::filesystem::directory_iterator it(path, error), end; !error && it != end;
       it.increment(error)) {
    if (++entries > artifact::kMaxDirectoryEntries) return false;
    const auto ext = it->path().extension();
    if (ext == ".gguf" || ext == ".gguf_file") return true;
  }
  return false;
}

std::expected<Checkpoint, Error> ReadConfiguredGgufDirectory(
    const std::filesystem::path& directory) {
  auto root = CheckpointDirectory(directory);
  if (!root) return std::unexpected(root.error());
  auto selected = SelectConfiguredGguf(*root);
  if (!selected) return std::unexpected(selected.error());

  auto config_file = OpenCheckpointFile(*root / "config.json", 0);
  if (!config_file) return std::unexpected(config_file.error());
  auto config_text = ReadDocument(*config_file, kMaxConfigBytes, 0);
  if (!config_text) return std::unexpected(config_text.error());
  auto config =
      json::Parse(*config_text, {.max_bytes = static_cast<std::size_t>(kMaxConfigBytes),
                                 .max_depth = kMaxConfigDepth,
                                 .max_values = std::size_t{1} << 20U,
                                 .max_string_bytes = static_cast<std::size_t>(kMaxConfigBytes)});
  if (!config || !config->root().is_object())
    return Fail(Rule::kConfig, "component config.json is not a bounded JSON object", 0);
  const auto root_value = config->root();
  const auto model_type = root_value.find("model_type");
  const auto class_name = root_value.find("_class_name");
  const auto architecture = model_type ? model_type : class_name;
  if (!architecture || !architecture->is_string() || !ValidArchitecture(architecture->string()))
    return Fail(Rule::kConfig, "component config.json has no valid model_type or _class_name", 0);
  auto config_metadata = FlattenMetadata(root_value);
  if (!config_metadata) return std::unexpected(config_metadata.error());

  auto checkpoint = ReadGgufImpl(selected->first, architecture->string(), selected->files);
  if (!checkpoint) return std::unexpected(checkpoint.error());
  std::map<std::string, MetaValue, std::less<>> merged;
  for (const auto& item : checkpoint->metadata) merged.emplace(item.key, item.value);
  for (const auto& item : *config_metadata) {
    const auto [found, inserted] = merged.emplace(item.key, item.value);
    if (!inserted && !SameValue(found->second, item.value))
      return Fail(Rule::kConfig, "component config and GGUF metadata disagree", 0);
    if (merged.size() > kMaxMetadata)
      return Fail(Rule::kBounds, "more metadata keys than the reader's cap", 0);
  }
  checkpoint->metadata.clear();
  checkpoint->metadata.reserve(merged.size());
  for (auto& [key, value] : merged)
    checkpoint->metadata.push_back({.key = key, .value = std::move(value)});
  checkpoint->architecture = architecture->string();
  checkpoint->files.push_back({.name = "config.json",
                               .path = config_file->path,
                               .bytes = config_file->bytes,
                               .device = config_file->device,
                               .inode = config_file->inode,
                               .parsed = {.bytes = config_text->size(),
                                          .sha256 = base::Sha256().Update(*config_text).Finish()}});
  return checkpoint;
}

std::expected<Checkpoint, Error> ParseGguf(std::span<const std::byte> file) {
  auto header = gg::Parse(file, HeaderLimits());
  if (!header) {
    return std::unexpected(FromHeader(header.error(), 0));
  }
  Budget budget;
  if (header->end > budget.header) {
    return Fail(Rule::kBounds, "GGUF headers beyond the reader's cap", 0);
  }
  budget.header -= header->end;
  auto f = Interpret(*header, file.size(), 0, budget);
  if (!f) {
    return std::unexpected(f.error());
  }
  const Split split = f->split.value_or(Split{.tensors = f->tensors.size() + f->skipped.size()});
  if (split.count != 1) {
    return Fail(Rule::kShards, "a split GGUF given as one file's bytes", 0);
  }
  if (split.tensors && *split.tensors != f->tensors.size() + f->skipped.size()) {
    return Fail(Rule::kShards, "split.tensors.count is not the split files' tensors", 0);
  }
  std::vector<File> files;
  files.push_back(std::move(*f));
  auto c = Assemble(std::move(files));
  if (!c) {
    return std::unexpected(c.error());
  }
  c->files.push_back({.name = "memory", .bytes = file.size()});
  return c;
}

}  // namespace llmp::import
