// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "import/readers/pytorch_zip.h"

#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "base/json.h"
#include "base/sha256.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "import/checkpoint.h"
#include "import/error.h"
#include "import/files.h"

namespace llmp::import {
namespace {

namespace json = base::json;

inline std::unexpected<Error> Fail(Rule rule, std::string_view reason, std::uint64_t file = kNoItem,
                                   ItemKind kind = ItemKind::kNone, std::uint64_t item = kNoItem) {
  return std::unexpected(
      Error{.rule = rule, .reason = reason, .file = file, .kind = kind, .item = item});
}

inline std::uint16_t ReadU16Le(const std::byte* p) noexcept {
  return static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(p[0]) |
                                    (std::to_integer<std::uint32_t>(p[1]) << 8U));
}

inline std::uint32_t ReadU32Le(const std::byte* p) noexcept {
  return static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(p[0])) |
         (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(p[1])) << 8U) |
         (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(p[2])) << 16U) |
         (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(p[3])) << 24U);
}

inline std::uint64_t ReadU64Le(const std::byte* p) noexcept {
  return static_cast<std::uint64_t>(ReadU32Le(p)) |
         (static_cast<std::uint64_t>(ReadU32Le(p + 4)) << 32U);
}

inline std::int32_t ReadI32Le(const std::byte* p) noexcept {
  return static_cast<std::int32_t>(ReadU32Le(p));
}

// NOLINTBEGIN(readability-redundant-member-init)
struct ZipEntry {
  std::string name{};
  std::uint64_t offset = 0;
  std::uint64_t size = 0;
};
// NOLINTEND(readability-redundant-member-init)

// Parses Central Directory of an uncompressed ZIP archive.
std::expected<std::map<std::string, ZipEntry, std::less<>>, Error> ParseZipDirectory(
    std::span<const std::byte> bytes, std::uint32_t file_index) {
  if (bytes.size() < 22) {
    return Fail(Rule::kContainer, "ZIP archive shorter than EOCD header", file_index);
  }

  // Scan backwards for EOCD signature 0x06054b50 within last 65535 + 22 bytes.
  const std::size_t max_scan = std::min(bytes.size(), static_cast<std::size_t>(65535 + 22));
  std::optional<std::size_t> eocd_pos;
  for (std::size_t i = bytes.size() - 22; i + max_scan >= bytes.size(); --i) {
    if (ReadU32Le(bytes.data() + i) == 0x06054b50U) {
      eocd_pos = i;
      break;
    }
    if (i == 0) break;
  }

  if (!eocd_pos) {
    return Fail(Rule::kContainer, "ZIP End of Central Directory signature not found", file_index);
  }

  const std::byte* eocd = bytes.data() + *eocd_pos;
  std::uint64_t total_entries = ReadU16Le(eocd + 10);
  std::uint64_t cd_size = ReadU32Le(eocd + 12);
  std::uint64_t cd_offset = ReadU32Le(eocd + 16);

  // Check for Zip64
  if (total_entries == 0xFFFFU || cd_offset == 0xFFFFFFFFU) {
    if (*eocd_pos >= 20) {
      const std::byte* locator = bytes.data() + *eocd_pos - 20;
      if (ReadU32Le(locator) == 0x07064b50U) {
        const std::uint64_t zip64_eocd_offset = ReadU64Le(locator + 8);
        if (zip64_eocd_offset <= bytes.size() && bytes.size() - zip64_eocd_offset >= 56) {
          const std::byte* zip64_eocd = bytes.data() + zip64_eocd_offset;
          if (ReadU32Le(zip64_eocd) == 0x06064b50U) {
            total_entries = ReadU64Le(zip64_eocd + 32);
            cd_size = ReadU64Le(zip64_eocd + 40);
            cd_offset = ReadU64Le(zip64_eocd + 48);
          }
        }
      }
    }
  }

  if (cd_offset > bytes.size() || cd_size > bytes.size() - cd_offset) {
    return Fail(Rule::kContainer, "ZIP Central Directory exceeds archive bounds", file_index);
  }

  if (total_entries > kMaxTensors * 2) {
    return Fail(Rule::kBounds, "ZIP archive exceeds maximum entry count", file_index);
  }

  std::map<std::string, ZipEntry, std::less<>> entries;
  std::size_t offset = cd_offset;
  for (std::uint64_t i = 0; i < total_entries; ++i) {
    if (offset > bytes.size() || bytes.size() - offset < 46) {
      return Fail(Rule::kContainer, "truncated ZIP Central Directory entry", file_index);
    }
    const std::byte* cd = bytes.data() + offset;
    if (ReadU32Le(cd) != 0x02014b50U) {
      return Fail(Rule::kContainer, "invalid Central Directory entry signature", file_index);
    }

    const std::uint16_t comp_method = ReadU16Le(cd + 10);
    if (comp_method != 0) {
      return Fail(Rule::kUnsupported, "compressed ZIP entries are not supported", file_index);
    }

    std::uint64_t comp_size = ReadU32Le(cd + 20);
    std::uint64_t uncomp_size = ReadU32Le(cd + 24);
    const std::uint16_t name_len = ReadU16Le(cd + 28);
    const std::uint16_t extra_len = ReadU16Le(cd + 30);
    const std::uint16_t comment_len = ReadU16Le(cd + 32);
    std::uint64_t local_offset = ReadU32Le(cd + 42);

    const std::size_t entry_header_size = 46 + static_cast<std::size_t>(name_len) +
                                          static_cast<std::size_t>(extra_len) +
                                          static_cast<std::size_t>(comment_len);
    if (bytes.size() - offset < entry_header_size) {
      return Fail(Rule::kContainer, "ZIP entry exceeds Central Directory bounds", file_index);
    }

    const std::string name(reinterpret_cast<const char*>(cd + 46), name_len);

    // Zip64 extra field check (PKWARE APPNOTE 4.5.3: 8-byte fields are present
    // in order [uncompressed_size, compressed_size, local_header_offset] only
    // when the corresponding 32-bit standard field is 0xFFFFFFFF).
    const bool need_uncomp = (uncomp_size == 0xFFFFFFFFU);
    const bool need_comp = (comp_size == 0xFFFFFFFFU);
    const bool need_offset = (local_offset == 0xFFFFFFFFU);
    if (need_uncomp || need_comp || need_offset) {
      std::size_t extra_pos = offset + 46 + name_len;
      const std::size_t extra_end = extra_pos + extra_len;
      bool found_zip64 = false;
      while (extra_pos < extra_end) {
        if (extra_end - extra_pos < 4) {
          return Fail(Rule::kContainer, "truncated ZIP extra field header", file_index);
        }
        const std::uint16_t tag = ReadU16Le(bytes.data() + extra_pos);
        const std::uint16_t field_size = ReadU16Le(bytes.data() + extra_pos + 2);
        extra_pos += 4;
        if (extra_end - extra_pos < field_size) {
          return Fail(Rule::kContainer, "ZIP extra field exceeds entry bounds", file_index);
        }
        if (tag == 0x0001U) {
          std::size_t cur = extra_pos;
          const std::size_t field_end = extra_pos + field_size;
          if (need_uncomp) {
            if (field_end - cur < 8) {
              return Fail(Rule::kContainer, "truncated ZIP64 uncompressed size", file_index);
            }
            uncomp_size = ReadU64Le(bytes.data() + cur);
            cur += 8;
          }
          if (need_comp) {
            if (field_end - cur < 8) {
              return Fail(Rule::kContainer, "truncated ZIP64 compressed size", file_index);
            }
            comp_size = ReadU64Le(bytes.data() + cur);
            cur += 8;
          }
          if (need_offset) {
            if (field_end - cur < 8) {
              return Fail(Rule::kContainer, "truncated ZIP64 local header offset", file_index);
            }
            local_offset = ReadU64Le(bytes.data() + cur);
          }
          found_zip64 = true;
          break;
        }
        extra_pos += field_size;
      }
      if (!found_zip64) {
        return Fail(Rule::kContainer, "missing ZIP64 extra field for 0xFFFFFFFF header value",
                    file_index);
      }
    }

    if (comp_size != uncomp_size) {
      return Fail(Rule::kContainer, "ZIP stored entry compressed and uncompressed sizes disagree",
                  file_index);
    }

    // Path traversal verification
    if (name.starts_with('/') || name.contains("..") || name.contains('\\')) {
      return Fail(Rule::kContainer, "ZIP entry path traversal or invalid path", file_index);
    }

    // Local file header verification
    if (local_offset > bytes.size() || bytes.size() - local_offset < 30) {
      return Fail(Rule::kContainer, "ZIP local file header exceeds archive bounds", file_index);
    }
    const std::byte* loc = bytes.data() + local_offset;
    if (ReadU32Le(loc) != 0x04034b50U) {
      return Fail(Rule::kContainer, "invalid ZIP local file header signature", file_index);
    }
    if (ReadU16Le(loc + 8) != 0) {
      return Fail(Rule::kUnsupported, "compressed ZIP local file header is not supported",
                  file_index);
    }

    const std::uint16_t loc_name_len = ReadU16Le(loc + 26);
    const std::uint16_t loc_extra_len = ReadU16Le(loc + 28);
    const std::uint64_t loc_header_len = 30ULL + static_cast<std::uint64_t>(loc_name_len) +
                                         static_cast<std::uint64_t>(loc_extra_len);
    if (bytes.size() - local_offset < loc_header_len) {
      return Fail(Rule::kContainer, "ZIP local file header exceeds archive bounds", file_index);
    }
    const std::uint64_t data_offset = local_offset + loc_header_len;

    if (data_offset > bytes.size() || uncomp_size > bytes.size() - data_offset) {
      return Fail(Rule::kContainer, "ZIP entry payload exceeds archive bounds", file_index);
    }

    if (!entries.emplace(name, ZipEntry{.name = name, .offset = data_offset, .size = uncomp_size})
             .second) {
      return Fail(Rule::kContainer, "duplicate entry name in ZIP archive", file_index);
    }
    offset += entry_header_size;
  }

  return entries;
}

// Allowed globals in non-executing PyTorch pickle.
bool IsAllowlistedGlobal(std::string_view module, std::string_view name) {
  if (module == "collections" && name == "OrderedDict") return true;
  if (module == "torch._utils" && (name == "_rebuild_tensor_v2" || name == "_rebuild_tensor")) {
    return true;
  }
  if (module == "torch") {
    return name == "FloatStorage" || name == "HalfStorage" || name == "BFloat16Storage" ||
           name == "DoubleStorage" || name == "LongStorage" || name == "IntStorage" ||
           name == "ShortStorage" || name == "CharStorage" || name == "ByteStorage" ||
           name == "BoolStorage";
  }
  return false;
}

struct StorageTypeInfo {
  std::string_view dtype;
  std::uint64_t elem_bytes;
};

std::optional<StorageTypeInfo> StorageInfo(std::string_view name) {
  if (name == "FloatStorage") return StorageTypeInfo{"F32", 4};
  if (name == "HalfStorage") return StorageTypeInfo{"F16", 2};
  if (name == "BFloat16Storage") return StorageTypeInfo{"BF16", 2};
  if (name == "DoubleStorage") return StorageTypeInfo{"F64", 8};
  if (name == "LongStorage") return StorageTypeInfo{"I64", 8};
  if (name == "IntStorage") return StorageTypeInfo{"I32", 4};
  if (name == "ShortStorage") return StorageTypeInfo{"I16", 2};
  if (name == "CharStorage") return StorageTypeInfo{"I8", 1};
  if (name == "ByteStorage") return StorageTypeInfo{"U8", 1};
  if (name == "BoolStorage") return StorageTypeInfo{"BOOL", 1};
  return std::nullopt;
}

struct PickleValue;
using PickleValuePtr = std::shared_ptr<PickleValue>;

struct PickleValue {
  enum class Kind : std::uint8_t {
    kNone,
    kBool,
    kInt,
    kString,
    kGlobal,
    kStorage,
    kTensor,
    kTuple,
    kDict,
    kMark,
  };
  // NOLINTBEGIN(readability-redundant-member-init)
  struct Global {
    std::string module{};
    std::string name{};
  };
  struct Storage {
    std::uint64_t elem_bytes = 0;
    // StorageInfo's static name: the parsed Tensor::dtype views it, and the
    // checkpoint outlives this pickle tree.
    std::string_view dtype{};
    std::uint64_t offset = 0;
    std::uint64_t size = 0;
  };
  using TupleItems = std::vector<PickleValuePtr>;
  using DictItems = std::vector<std::pair<std::string, PickleValuePtr>>;
  using Payload =
      std::variant<std::monostate, bool, std::int64_t, std::string, std::unique_ptr<Global>,
                   std::unique_ptr<Storage>, std::unique_ptr<Tensor>, TupleItems, DictItems>;

  Kind kind = Kind::kNone;
  Payload payload{};

  static PickleValue None() { return {.kind = Kind::kNone}; }
  // NOLINTEND(readability-redundant-member-init)
  static PickleValue Mark() { return {.kind = Kind::kMark}; }
  static PickleValue Bool(bool v) { return {.kind = Kind::kBool, .payload = v}; }
  static PickleValue Int(std::int64_t v) { return {.kind = Kind::kInt, .payload = v}; }
  static PickleValue String(std::string v) {
    return {.kind = Kind::kString, .payload = std::move(v)};
  }
  static PickleValue MakeGlobal(std::string mod, std::string name) {
    return {.kind = Kind::kGlobal,
            .payload = std::make_unique<Global>(Global{std::move(mod), std::move(name)})};
  }
  static PickleValue MakeStorage(std::uint64_t elem_bytes, std::string_view dtype,
                                 std::uint64_t offset, std::uint64_t size) {
    return {.kind = Kind::kStorage,
            .payload = std::make_unique<Storage>(Storage{elem_bytes, dtype, offset, size})};
  }
  static PickleValue MakeTensor(Tensor t) {
    return {.kind = Kind::kTensor, .payload = std::make_unique<Tensor>(std::move(t))};
  }
  static PickleValue EmptyTuple() { return {.kind = Kind::kTuple, .payload = TupleItems{}}; }
  static PickleValue EmptyDict() { return {.kind = Kind::kDict, .payload = DictItems{}}; }

  std::int64_t int_val() const { return kind == Kind::kInt ? std::get<std::int64_t>(payload) : 0; }
  const std::string& str_val() const {
    static const std::string kEmpty;
    return kind == Kind::kString ? std::get<std::string>(payload) : kEmpty;
  }
  const Global& global() const { return *std::get<std::unique_ptr<Global>>(payload); }
  const Storage& storage() const { return *std::get<std::unique_ptr<Storage>>(payload); }
  Tensor* tensor() {
    return kind == Kind::kTensor ? std::get<std::unique_ptr<Tensor>>(payload).get() : nullptr;
  }
  const Tensor* tensor() const {
    return kind == Kind::kTensor ? std::get<std::unique_ptr<Tensor>>(payload).get() : nullptr;
  }
  TupleItems& tuple_items() { return std::get<TupleItems>(payload); }
  const TupleItems& tuple_items() const { return std::get<TupleItems>(payload); }
  DictItems& dict_items() { return std::get<DictItems>(payload); }
  const DictItems& dict_items() const { return std::get<DictItems>(payload); }
};
static_assert(sizeof(PickleValue) <= 48);

std::expected<std::string, Error> ReadLine(std::span<const std::byte> bytes, std::size_t& pos,
                                           std::uint32_t file) {
  const std::size_t start = pos;
  while (pos < bytes.size() && static_cast<char>(bytes[pos]) != '\n') {
    ++pos;
  }
  if (pos >= bytes.size()) {
    return Fail(Rule::kContainer, "truncated line in pickle data", file);
  }
  std::string s(reinterpret_cast<const char*>(bytes.data() + start), pos - start);
  ++pos;
  if (!s.empty() && s.back() == '\r') {
    s.pop_back();
  }
  return s;
}

std::expected<void, Error> Flatten(const PickleValuePtr& root, std::vector<Tensor>& out,
                                   std::uint32_t file_index) {
  if (!root) return {};
  constexpr std::size_t kMaxDictDepth = 256;
  constexpr std::size_t kMaxFlattenedItems = 65536;
  constexpr std::size_t kMaxFlattenedTensors = 32768;
  constexpr std::size_t kMaxTensorNameBytes = 4096;
  struct Frame {
    const PickleValue* dict = nullptr;
    std::string prefix;
    std::size_t next_idx = 0;
  };
  std::vector<Frame> frames;
  std::unordered_set<const PickleValue*> active;
  std::unordered_set<std::string> seen_names;
  active.insert(root.get());
  frames.push_back(Frame{.dict = root.get(), .prefix = "", .next_idx = 0});
  std::size_t visited_items = 0;
  while (!frames.empty()) {
    Frame& cur = frames.back();
    if (cur.next_idx >= cur.dict->dict_items().size()) {
      active.erase(cur.dict);
      frames.pop_back();
      continue;
    }
    if (++visited_items > kMaxFlattenedItems) {
      return Fail(Rule::kBounds, "pytorch_zip: dictionary traversal exceeds maximum item bound",
                  file_index);
    }
    const auto& [key, subval] = cur.dict->dict_items()[cur.next_idx++];
    if (!subval) continue;
    if (cur.prefix.size() + 1 + key.size() > kMaxTensorNameBytes) {
      return Fail(Rule::kBounds, "pytorch_zip: flattened tensor name exceeds maximum length",
                  file_index);
    }
    std::string name = cur.prefix.empty() ? key : cur.prefix + "." + key;
    if (subval->kind == PickleValue::Kind::kDict) {
      if (active.contains(subval.get())) {
        return Fail(Rule::kContainer, "pytorch_zip: cyclic dictionary in pickle", file_index);
      }
      if (frames.size() >= kMaxDictDepth) {
        return Fail(Rule::kBounds, "pytorch_zip: dictionary nesting exceeds maximum depth",
                    file_index);
      }
      active.insert(subval.get());
      frames.push_back(Frame{.dict = subval.get(), .prefix = std::move(name), .next_idx = 0});
    } else if (subval->kind == PickleValue::Kind::kTensor) {
      if (out.size() >= kMaxFlattenedTensors) {
        return Fail(Rule::kBounds, "pytorch_zip: flattened tensor count exceeds maximum bound",
                    file_index);
      }
      if (!seen_names.insert(name).second || !subval->tensor()) {
        return Fail(Rule::kContainer, "duplicate tensor name in PyTorch checkpoint", file_index);
      }
      Tensor t = *subval->tensor();
      t.name = std::move(name);
      out.push_back(std::move(t));
    }
  }
  return {};
}

// Parses data.pkl using a bounded, non-executing pickle protocol state machine.
// NOLINTNEXTLINE(readability-function-size)
std::expected<std::vector<Tensor>, Error> ParsePickleData(
    std::span<const std::byte> pkl_bytes, const std::string& prefix,
    const std::map<std::string, ZipEntry, std::less<>>& entries, std::uint32_t file_index) {
  constexpr std::size_t kMaxPickleStackItems = std::size_t{1} << 20U;
  constexpr std::size_t kMaxPickleTotalStringBytes = std::size_t{64} << 20U;

  struct PickleArena {
    std::vector<PickleValuePtr> nodes;
    PickleArena() = default;
    PickleArena(const PickleArena&) = delete;
    PickleArena& operator=(const PickleArena&) = delete;
    PickleArena(PickleArena&&) = delete;
    PickleArena& operator=(PickleArena&&) = delete;
    PickleValuePtr Make(PickleValue&& v) {
      auto ptr = std::make_shared<PickleValue>(std::move(v));
      nodes.push_back(ptr);
      return ptr;
    }
    ~PickleArena() {
      // Clear child references while `nodes` holds a reference to every node,
      // breaking any memoized reference cycles and preventing recursive
      // shared_ptr destruction on deep graphs.
      for (auto& node : nodes) {
        node->payload = std::monostate{};
      }
    }
  } arena;

  std::vector<PickleValuePtr> stack;
  std::map<std::uint32_t, PickleValuePtr> memo;
  std::size_t pos = 0;
  std::size_t total_container_items = 0;
  std::size_t total_string_bytes = 0;

  auto Push = [&](PickleValuePtr v) -> std::expected<void, Error> {
    if (stack.size() >= kMaxPickleStackItems) {
      return Fail(Rule::kBounds, "pickle stack exceeds maximum item cap", file_index);
    }
    stack.push_back(std::move(v));
    return {};
  };

  auto MakeNode = [&](PickleValue&& v) -> std::expected<PickleValuePtr, Error> {
    if (arena.nodes.size() >= kMaxPickleStackItems) {
      return Fail(Rule::kBounds, "pickle node count exceeds maximum item cap", file_index);
    }
    return arena.Make(std::move(v));
  };

  auto ChargeString = [&](std::size_t n) -> std::expected<void, Error> {
    if (n > kMaxPickleTotalStringBytes - total_string_bytes) {
      return Fail(Rule::kBounds, "pickle string allocation exceeds maximum byte cap", file_index);
    }
    total_string_bytes += n;
    return {};
  };

  auto ChargeItems = [&](std::size_t n) -> std::expected<void, Error> {
    if (n > kMaxPickleStackItems - total_container_items) {
      return Fail(Rule::kBounds, "pickle container items exceed maximum item cap", file_index);
    }
    total_container_items += n;
    return {};
  };

  auto PutMemo = [&](std::uint32_t idx, const PickleValuePtr& v) -> std::expected<void, Error> {
    if (auto it = memo.find(idx); it != memo.end()) {
      it->second = v;
      return {};
    }
    if (memo.size() >= kMaxPickleStackItems) {
      return Fail(Rule::kBounds, "pickle memo exceeds maximum entry cap", file_index);
    }
    if (auto ok = ChargeItems(1); !ok) return std::unexpected(ok.error());
    memo.emplace(idx, v);
    return {};
  };

  auto Pop = [&]() -> std::expected<PickleValuePtr, Error> {
    if (stack.empty()) {
      return Fail(Rule::kContainer, "pickle stack underflow", file_index);
    }
    PickleValuePtr v = std::move(stack.back());
    stack.pop_back();
    return v;
  };

  bool saw_stop = false;
  while (pos < pkl_bytes.size()) {
    const auto op = std::to_integer<std::uint8_t>(pkl_bytes[pos++]);
    switch (op) {
      case 0x80: {  // PROTO
        if (pos >= pkl_bytes.size()) {
          return Fail(Rule::kContainer, "truncated PROTO opcode", file_index);
        }
        const auto proto = std::to_integer<std::uint8_t>(pkl_bytes[pos++]);
        if (proto < 2 || proto > 5) {
          return Fail(Rule::kUnsupported, "unsupported pickle protocol version", file_index);
        }
        break;
      }
      case '.': {  // STOP
        saw_stop = true;
        goto parse_complete;
      }
      case '(': {  // MARK
        auto node = MakeNode(PickleValue::Mark());
        if (!node) return std::unexpected(node.error());
        if (auto ok = Push(std::move(*node)); !ok) return std::unexpected(ok.error());
        break;
      }
      case '}': {  // EMPTY_DICT
        auto node = MakeNode(PickleValue::EmptyDict());
        if (!node) return std::unexpected(node.error());
        if (auto ok = Push(std::move(*node)); !ok) return std::unexpected(ok.error());
        break;
      }
      case ')': {  // EMPTY_TUPLE
        auto node = MakeNode(PickleValue::EmptyTuple());
        if (!node) return std::unexpected(node.error());
        if (auto ok = Push(std::move(*node)); !ok) return std::unexpected(ok.error());
        break;
      }
      case 'd': {  // DICT
        std::size_t mark_pos = stack.size();
        while (mark_pos > 0 && stack[mark_pos - 1]->kind != PickleValue::Kind::kMark) {
          --mark_pos;
        }
        if (mark_pos == 0) {
          return Fail(Rule::kContainer, "DICT opcode without MARK", file_index);
        }
        --mark_pos;  // point to MARK
        auto dict = MakeNode(PickleValue::EmptyDict());
        if (!dict) return std::unexpected(dict.error());
        const std::size_t span = stack.size() - (mark_pos + 1);
        if (span % 2 != 0) {
          return Fail(Rule::kContainer, "odd number of elements for DICT", file_index);
        }
        if (auto ok = ChargeItems(span / 2); !ok) return std::unexpected(ok.error());
        for (std::size_t i = mark_pos + 1; i < stack.size(); i += 2) {
          const std::string& key_str = stack[i]->str_val();
          if (auto ok = ChargeString(key_str.size()); !ok) return std::unexpected(ok.error());
          (*dict)->dict_items().emplace_back(key_str, stack[i + 1]);
        }
        stack.erase(stack.begin() + static_cast<std::ptrdiff_t>(mark_pos), stack.end());
        if (auto ok = Push(std::move(*dict)); !ok) return std::unexpected(ok.error());
        break;
      }
      case 's': {  // SETITEM
        auto val = Pop();
        if (!val) return std::unexpected(val.error());
        auto key = Pop();
        if (!key) return std::unexpected(key.error());
        if (stack.empty() || stack.back()->kind != PickleValue::Kind::kDict) {
          return Fail(Rule::kContainer, "SETITEM without dict on stack", file_index);
        }
        if (auto ok = ChargeItems(1); !ok) return std::unexpected(ok.error());
        const std::string& key_str = (*key)->str_val();
        if (auto ok = ChargeString(key_str.size()); !ok) return std::unexpected(ok.error());
        stack.back()->dict_items().emplace_back(key_str, *val);
        break;
      }
      case 'u': {  // SETITEMS
        std::size_t mark_pos = stack.size();
        while (mark_pos > 0 && stack[mark_pos - 1]->kind != PickleValue::Kind::kMark) {
          --mark_pos;
        }
        if (mark_pos == 0 || mark_pos - 1 >= stack.size() ||
            stack[mark_pos - 1]->kind != PickleValue::Kind::kMark) {
          return Fail(Rule::kContainer, "SETITEMS without MARK", file_index);
        }
        const std::size_t dict_idx = mark_pos - 2;
        if (dict_idx >= stack.size() || stack[dict_idx]->kind != PickleValue::Kind::kDict) {
          return Fail(Rule::kContainer, "SETITEMS without dict below MARK", file_index);
        }
        const std::size_t span = stack.size() - mark_pos;
        if (span % 2 != 0) {
          return Fail(Rule::kContainer, "odd number of elements for SETITEMS", file_index);
        }
        if (auto ok = ChargeItems(span / 2); !ok) return std::unexpected(ok.error());
        for (std::size_t i = mark_pos; i < stack.size(); i += 2) {
          const std::string& key_str = stack[i]->str_val();
          if (auto ok = ChargeString(key_str.size()); !ok) return std::unexpected(ok.error());
          stack[dict_idx]->dict_items().emplace_back(key_str, stack[i + 1]);
        }
        stack.erase(stack.begin() + static_cast<std::ptrdiff_t>(mark_pos - 1), stack.end());
        break;
      }
      case 't': {  // TUPLE
        std::size_t mark_pos = stack.size();
        while (mark_pos > 0 && stack[mark_pos - 1]->kind != PickleValue::Kind::kMark) {
          --mark_pos;
        }
        if (mark_pos == 0) {
          return Fail(Rule::kContainer, "TUPLE opcode without MARK", file_index);
        }
        --mark_pos;
        auto tuple = MakeNode(PickleValue::EmptyTuple());
        if (!tuple) return std::unexpected(tuple.error());
        if (auto ok = ChargeItems(stack.size() - (mark_pos + 1)); !ok) {
          return std::unexpected(ok.error());
        }
        for (std::size_t i = mark_pos + 1; i < stack.size(); ++i) {
          (*tuple)->tuple_items().push_back(stack[i]);
        }
        stack.erase(stack.begin() + static_cast<std::ptrdiff_t>(mark_pos), stack.end());
        if (auto ok = Push(std::move(*tuple)); !ok) return std::unexpected(ok.error());
        break;
      }
      case 0x85: {  // TUPLE1
        auto v = Pop();
        if (!v) return std::unexpected(v.error());
        auto t = MakeNode(PickleValue::EmptyTuple());
        if (!t) return std::unexpected(t.error());
        if (auto ok = ChargeItems(1); !ok) return std::unexpected(ok.error());
        (*t)->tuple_items().push_back(*v);
        if (auto ok = Push(std::move(*t)); !ok) return std::unexpected(ok.error());
        break;
      }
      case 0x86: {  // TUPLE2
        auto v2 = Pop();
        if (!v2) return std::unexpected(v2.error());
        auto v1 = Pop();
        if (!v1) return std::unexpected(v1.error());
        auto t = MakeNode(PickleValue::EmptyTuple());
        if (!t) return std::unexpected(t.error());
        if (auto ok = ChargeItems(2); !ok) return std::unexpected(ok.error());
        (*t)->tuple_items().push_back(*v1);
        (*t)->tuple_items().push_back(*v2);
        if (auto ok = Push(std::move(*t)); !ok) return std::unexpected(ok.error());
        break;
      }
      case 0x87: {  // TUPLE3
        auto v3 = Pop();
        if (!v3) return std::unexpected(v3.error());
        auto v2 = Pop();
        if (!v2) return std::unexpected(v2.error());
        auto v1 = Pop();
        if (!v1) return std::unexpected(v1.error());
        auto t = MakeNode(PickleValue::EmptyTuple());
        if (!t) return std::unexpected(t.error());
        if (auto ok = ChargeItems(3); !ok) return std::unexpected(ok.error());
        (*t)->tuple_items().push_back(*v1);
        (*t)->tuple_items().push_back(*v2);
        (*t)->tuple_items().push_back(*v3);
        if (auto ok = Push(std::move(*t)); !ok) return std::unexpected(ok.error());
        break;
      }
      case 'J': {  // BININT
        if (pkl_bytes.size() - pos < 4) {
          return Fail(Rule::kContainer, "truncated BININT", file_index);
        }
        const std::int32_t val = ReadI32Le(pkl_bytes.data() + pos);
        pos += 4;
        auto node = MakeNode(PickleValue::Int(val));
        if (!node) return std::unexpected(node.error());
        if (auto ok = Push(std::move(*node)); !ok) return std::unexpected(ok.error());
        break;
      }
      case 'K': {  // BININT1
        if (pos >= pkl_bytes.size()) {
          return Fail(Rule::kContainer, "truncated BININT1", file_index);
        }
        const std::int64_t val = std::to_integer<std::uint8_t>(pkl_bytes[pos++]);
        auto node = MakeNode(PickleValue::Int(val));
        if (!node) return std::unexpected(node.error());
        if (auto ok = Push(std::move(*node)); !ok) return std::unexpected(ok.error());
        break;
      }
      case 'M': {  // BININT2
        if (pkl_bytes.size() - pos < 2) {
          return Fail(Rule::kContainer, "truncated BININT2", file_index);
        }
        const std::int64_t val = ReadU16Le(pkl_bytes.data() + pos);
        pos += 2;
        auto node = MakeNode(PickleValue::Int(val));
        if (!node) return std::unexpected(node.error());
        if (auto ok = Push(std::move(*node)); !ok) return std::unexpected(ok.error());
        break;
      }
      case 0x8a: {  // LONG1
        if (pos >= pkl_bytes.size()) {
          return Fail(Rule::kContainer, "truncated LONG1", file_index);
        }
        const std::size_t n = std::to_integer<std::uint8_t>(pkl_bytes[pos++]);
        if (pkl_bytes.size() - pos < n) {
          return Fail(Rule::kContainer, "truncated LONG1 payload", file_index);
        }
        std::int64_t val = 0;
        if (n <= 8) {
          for (std::size_t i = 0; i < n; ++i) {
            val |= static_cast<std::int64_t>(std::to_integer<std::uint8_t>(pkl_bytes[pos + i]))
                   << (i * 8U);
          }
          if (n > 0 && (std::to_integer<std::uint8_t>(pkl_bytes[pos + n - 1]) & 0x80U) != 0) {
            for (std::size_t i = n; i < 8; ++i) {
              val |= static_cast<std::int64_t>(0xFF) << (i * 8U);
            }
          }
        } else {
          return Fail(Rule::kBounds, "pickle LONG1 integer exceeds 64 bits", file_index);
        }
        pos += n;
        auto node = MakeNode(PickleValue::Int(val));
        if (!node) return std::unexpected(node.error());
        if (auto ok = Push(std::move(*node)); !ok) return std::unexpected(ok.error());
        break;
      }
      case 0x89: {  // NEWFALSE
        auto node = MakeNode(PickleValue::Bool(false));
        if (!node) return std::unexpected(node.error());
        if (auto ok = Push(std::move(*node)); !ok) return std::unexpected(ok.error());
        break;
      }
      case 0x88: {  // NEWTRUE
        auto node = MakeNode(PickleValue::Bool(true));
        if (!node) return std::unexpected(node.error());
        if (auto ok = Push(std::move(*node)); !ok) return std::unexpected(ok.error());
        break;
      }
      case 'N': {  // NONE
        auto node = MakeNode(PickleValue::None());
        if (!node) return std::unexpected(node.error());
        if (auto ok = Push(std::move(*node)); !ok) return std::unexpected(ok.error());
        break;
      }
      case 0x8c: {  // SHORT_BINUNICODE
        if (pos >= pkl_bytes.size()) {
          return Fail(Rule::kContainer, "truncated SHORT_BINUNICODE", file_index);
        }
        const std::size_t n = std::to_integer<std::uint8_t>(pkl_bytes[pos++]);
        if (pkl_bytes.size() - pos < n) {
          return Fail(Rule::kContainer, "truncated SHORT_BINUNICODE payload", file_index);
        }
        if (auto ok = ChargeString(n); !ok) return std::unexpected(ok.error());
        std::string s(reinterpret_cast<const char*>(pkl_bytes.data() + pos), n);
        pos += n;
        auto node = MakeNode(PickleValue::String(std::move(s)));
        if (!node) return std::unexpected(node.error());
        if (auto ok = Push(std::move(*node)); !ok) return std::unexpected(ok.error());
        break;
      }
      case 'X': {  // BINUNICODE
        if (pkl_bytes.size() - pos < 4) {
          return Fail(Rule::kContainer, "truncated BINUNICODE", file_index);
        }
        const std::size_t n = ReadU32Le(pkl_bytes.data() + pos);
        pos += 4;
        if (pkl_bytes.size() - pos < n) {
          return Fail(Rule::kContainer, "truncated BINUNICODE payload", file_index);
        }
        if (auto ok = ChargeString(n); !ok) return std::unexpected(ok.error());
        std::string s(reinterpret_cast<const char*>(pkl_bytes.data() + pos), n);
        pos += n;
        auto node = MakeNode(PickleValue::String(std::move(s)));
        if (!node) return std::unexpected(node.error());
        if (auto ok = Push(std::move(*node)); !ok) return std::unexpected(ok.error());
        break;
      }
      case 'U': {  // SHORT_BINSTRING
        if (pos >= pkl_bytes.size()) {
          return Fail(Rule::kContainer, "truncated SHORT_BINSTRING", file_index);
        }
        const std::size_t n = std::to_integer<std::uint8_t>(pkl_bytes[pos++]);
        if (pkl_bytes.size() - pos < n) {
          return Fail(Rule::kContainer, "truncated SHORT_BINSTRING payload", file_index);
        }
        if (auto ok = ChargeString(n); !ok) return std::unexpected(ok.error());
        std::string s(reinterpret_cast<const char*>(pkl_bytes.data() + pos), n);
        pos += n;
        auto node = MakeNode(PickleValue::String(std::move(s)));
        if (!node) return std::unexpected(node.error());
        if (auto ok = Push(std::move(*node)); !ok) return std::unexpected(ok.error());
        break;
      }
      case 'T': {  // BINSTRING
        if (pkl_bytes.size() - pos < 4) {
          return Fail(Rule::kContainer, "truncated BINSTRING", file_index);
        }
        const std::size_t n = ReadU32Le(pkl_bytes.data() + pos);
        pos += 4;
        if (pkl_bytes.size() - pos < n) {
          return Fail(Rule::kContainer, "truncated BINSTRING payload", file_index);
        }
        if (auto ok = ChargeString(n); !ok) return std::unexpected(ok.error());
        std::string s(reinterpret_cast<const char*>(pkl_bytes.data() + pos), n);
        pos += n;
        auto node = MakeNode(PickleValue::String(std::move(s)));
        if (!node) return std::unexpected(node.error());
        if (auto ok = Push(std::move(*node)); !ok) return std::unexpected(ok.error());
        break;
      }
      case 'q': {  // BINPUT
        if (pos >= pkl_bytes.size()) {
          return Fail(Rule::kContainer, "truncated BINPUT", file_index);
        }
        const auto idx = std::to_integer<std::uint8_t>(pkl_bytes[pos++]);
        if (stack.empty()) {
          return Fail(Rule::kContainer, "BINPUT with empty stack", file_index);
        }
        if (auto ok = PutMemo(idx, stack.back()); !ok) return std::unexpected(ok.error());
        break;
      }
      case 'r': {  // LONG_BINPUT
        if (pkl_bytes.size() - pos < 4) {
          return Fail(Rule::kContainer, "truncated LONG_BINPUT", file_index);
        }
        const std::uint32_t idx = ReadU32Le(pkl_bytes.data() + pos);
        pos += 4;
        if (stack.empty()) {
          return Fail(Rule::kContainer, "LONG_BINPUT with empty stack", file_index);
        }
        if (auto ok = PutMemo(idx, stack.back()); !ok) return std::unexpected(ok.error());
        break;
      }
      case 0x94: {  // MEMOIZE
        if (stack.empty()) {
          return Fail(Rule::kContainer, "MEMOIZE with empty stack", file_index);
        }
        if (auto ok = PutMemo(static_cast<std::uint32_t>(memo.size()), stack.back()); !ok) {
          return std::unexpected(ok.error());
        }
        break;
      }
      case 'h': {  // BINGET
        if (pos >= pkl_bytes.size()) {
          return Fail(Rule::kContainer, "truncated BINGET", file_index);
        }
        const auto idx = std::to_integer<std::uint8_t>(pkl_bytes[pos++]);
        auto it = memo.find(idx);
        if (it == memo.end()) {
          return Fail(Rule::kContainer, "BINGET index not found in memo", file_index);
        }
        if (auto ok = Push(it->second); !ok) return std::unexpected(ok.error());
        break;
      }
      case 'j': {  // LONG_BINGET
        if (pkl_bytes.size() - pos < 4) {
          return Fail(Rule::kContainer, "truncated LONG_BINGET", file_index);
        }
        const std::uint32_t idx = ReadU32Le(pkl_bytes.data() + pos);
        pos += 4;
        auto it = memo.find(idx);
        if (it == memo.end()) {
          return Fail(Rule::kContainer, "LONG_BINGET index not found in memo", file_index);
        }
        if (auto ok = Push(it->second); !ok) return std::unexpected(ok.error());
        break;
      }
      case 'c': {  // GLOBAL
        auto mod = ReadLine(pkl_bytes, pos, file_index);
        if (!mod) return std::unexpected(mod.error());
        auto name = ReadLine(pkl_bytes, pos, file_index);
        if (!name) return std::unexpected(name.error());
        if (!IsAllowlistedGlobal(*mod, *name)) {
          return Fail(Rule::kUnsupported, "PyTorch pickle references a non-allowlisted global",
                      file_index);
        }
        if (auto ok = ChargeString(mod->size() + name->size()); !ok) {
          return std::unexpected(ok.error());
        }
        auto node = MakeNode(PickleValue::MakeGlobal(std::move(*mod), std::move(*name)));
        if (!node) return std::unexpected(node.error());
        if (auto ok = Push(std::move(*node)); !ok) return std::unexpected(ok.error());
        break;
      }
      case 0x93: {  // STACK_GLOBAL
        auto name = Pop();
        if (!name) return std::unexpected(name.error());
        auto mod = Pop();
        if (!mod) return std::unexpected(mod.error());
        if (!IsAllowlistedGlobal((*mod)->str_val(), (*name)->str_val())) {
          return Fail(Rule::kUnsupported, "PyTorch pickle references a non-allowlisted global",
                      file_index);
        }
        if (auto ok = ChargeString((*mod)->str_val().size() + (*name)->str_val().size()); !ok) {
          return std::unexpected(ok.error());
        }
        auto node = MakeNode(PickleValue::MakeGlobal((*mod)->str_val(), (*name)->str_val()));
        if (!node) return std::unexpected(node.error());
        if (auto ok = Push(std::move(*node)); !ok) return std::unexpected(ok.error());
        break;
      }
      case 'Q': {  // BINPERSID
        auto pid = Pop();
        if (!pid) return std::unexpected(pid.error());
        if ((*pid)->kind != PickleValue::Kind::kTuple || (*pid)->tuple_items().size() != 5) {
          return Fail(Rule::kContainer, "invalid persistent id tuple structure", file_index);
        }
        if ((*pid)->tuple_items()[0]->kind != PickleValue::Kind::kString ||
            (*pid)->tuple_items()[0]->str_val() != "storage") {
          return Fail(Rule::kContainer, "persistent id is not a storage reference", file_index);
        }
        const auto& sclass = (*pid)->tuple_items()[1];
        if (sclass->kind != PickleValue::Kind::kGlobal || sclass->global().module != "torch") {
          return Fail(Rule::kContainer, "invalid storage class in persistent id", file_index);
        }
        auto sinfo = StorageInfo(sclass->global().name);
        if (!sinfo) {
          return Fail(Rule::kUnsupported, "unsupported storage class in persistent id", file_index);
        }
        if ((*pid)->tuple_items()[2]->kind != PickleValue::Kind::kString ||
            (*pid)->tuple_items()[2]->str_val().empty() ||
            (*pid)->tuple_items()[4]->kind != PickleValue::Kind::kInt) {
          return Fail(Rule::kContainer, "invalid storage key or numel type in persistent id",
                      file_index);
        }
        const std::string& key = (*pid)->tuple_items()[2]->str_val();
        const std::int64_t numel_raw = (*pid)->tuple_items()[4]->int_val();
        if (numel_raw < 0) {
          return Fail(Rule::kBounds, "negative storage numel", file_index);
        }
        const auto numel = static_cast<std::uint64_t>(numel_raw);

        std::string entry_name = prefix;
        entry_name += "data/";
        entry_name += key;
        auto it = entries.find(entry_name);
        if (it == entries.end()) {
          return Fail(Rule::kContainer, "storage payload entry not found in zip archive",
                      file_index);
        }
        std::uint64_t expected_storage_bytes = 0;
        if (__builtin_mul_overflow(numel, sinfo->elem_bytes, &expected_storage_bytes) ||
            it->second.size != expected_storage_bytes) {
          return Fail(Rule::kContainer, "storage entry size mismatch with numel", file_index);
        }

        auto s = MakeNode(PickleValue::MakeStorage(sinfo->elem_bytes, sinfo->dtype,
                                                   it->second.offset, it->second.size));
        if (!s) return std::unexpected(s.error());
        if (auto ok = Push(std::move(*s)); !ok) return std::unexpected(ok.error());
        break;
      }
      case 'R': {  // REDUCE
        auto args = Pop();
        if (!args) return std::unexpected(args.error());
        auto callable = Pop();
        if (!callable) return std::unexpected(callable.error());
        if ((*callable)->kind != PickleValue::Kind::kGlobal) {
          return Fail(Rule::kContainer, "REDUCE callable is not a Global", file_index);
        }
        if ((*callable)->global().module == "torch._utils" &&
            ((*callable)->global().name == "_rebuild_tensor_v2" ||
             (*callable)->global().name == "_rebuild_tensor")) {
          if ((*args)->kind != PickleValue::Kind::kTuple || (*args)->tuple_items().size() < 4) {
            return Fail(Rule::kContainer, "invalid args tuple for _rebuild_tensor", file_index);
          }
          const auto& storage = (*args)->tuple_items()[0];
          if (storage->kind != PickleValue::Kind::kStorage) {
            return Fail(Rule::kContainer, "_rebuild_tensor arg 0 is not Storage", file_index);
          }
          if ((*args)->tuple_items()[1]->kind != PickleValue::Kind::kInt) {
            return Fail(Rule::kContainer, "_rebuild_tensor arg 1 is not Int", file_index);
          }
          const std::int64_t offset_raw = (*args)->tuple_items()[1]->int_val();
          if (offset_raw < 0) {
            return Fail(Rule::kBounds, "negative tensor storage offset", file_index);
          }
          const auto storage_offset = static_cast<std::uint64_t>(offset_raw);

          const auto& size_tup = (*args)->tuple_items()[2];
          const auto& stride_tup = (*args)->tuple_items()[3];
          if (size_tup->kind != PickleValue::Kind::kTuple ||
              stride_tup->kind != PickleValue::Kind::kTuple) {
            return Fail(Rule::kContainer, "size or stride is not a tuple", file_index);
          }

          std::vector<std::uint64_t> dims;
          if (size_tup->tuple_items().empty()) {
            dims = {1};  // 0-D scalar tensor represented as 1D [1]
          } else {
            for (const auto& d : size_tup->tuple_items()) {
              if (d->kind != PickleValue::Kind::kInt || d->int_val() <= 0) {
                return Fail(Rule::kContainer, "non-positive dimension in PyTorch tensor",
                            file_index);
              }
              dims.push_back(static_cast<std::uint64_t>(d->int_val()));
            }
          }

          // Check rank and squeeze singleton dimensions if rank > 4
          if (dims.size() > 4) {
            std::vector<std::uint64_t> sq;
            for (auto d : dims) {
              if (d != 1) sq.push_back(d);
            }
            if (sq.size() <= 4) {
              while (sq.empty()) sq.push_back(1);
              dims = sq;
            } else {
              return Fail(Rule::kUnsupported, "PyTorch tensor rank > 4 not supported", file_index);
            }
          }

          // Verify row-major contiguous strides on original dimensions
          if (stride_tup->tuple_items().size() != size_tup->tuple_items().size()) {
            return Fail(Rule::kContainer, "pytorch_zip: tensor size and stride rank mismatch",
                        file_index);
          }
          std::uint64_t stride_mult = 1;
          for (std::size_t d = size_tup->tuple_items().size(); d-- > 0;) {
            const auto s_dim = static_cast<std::uint64_t>(size_tup->tuple_items()[d]->int_val());
            if (stride_tup->tuple_items()[d]->kind != PickleValue::Kind::kInt) {
              return Fail(Rule::kContainer, "non-integer stride in PyTorch tensor", file_index);
            }
            const std::int64_t s_stride_raw = stride_tup->tuple_items()[d]->int_val();
            if (s_stride_raw < 0) {
              return Fail(Rule::kContainer, "negative stride in PyTorch tensor", file_index);
            }
            const auto s_stride = static_cast<std::uint64_t>(s_stride_raw);
            if (s_dim > 1 && s_stride != stride_mult) {
              return Fail(Rule::kUnsupported, "non-contiguous PyTorch tensor layout not supported",
                          file_index);
            }
            if (__builtin_mul_overflow(stride_mult, s_dim, &stride_mult)) {
              return Fail(Rule::kBounds, "PyTorch tensor stride product overflows", file_index);
            }
          }

          std::uint64_t numel = 1;
          for (const auto d : dims) {
            if (__builtin_mul_overflow(numel, d, &numel)) {
              return Fail(Rule::kBounds, "tensor dimensions overflow element count", file_index);
            }
          }

          const auto& s_info = storage->storage();
          const std::uint64_t max_elems = s_info.size / s_info.elem_bytes;
          if (storage_offset > max_elems || numel > max_elems - storage_offset) {
            return Fail(Rule::kBounds, "tensor extent exceeds storage bounds", file_index);
          }

          // GGML's innermost-first axis order (matching safetensors.cc), while
          // t.dims keeps PyTorch's outermost-first order.
          if (dims.size() > format::kMaxDims) {
            return Fail(Rule::kContainer, "invalid tensor dimensions for Shape", file_index);
          }
          format::Shape shape;
          shape.rank = static_cast<std::uint8_t>(dims.size());
          for (std::size_t d = 0; d < dims.size(); ++d) {
            shape.ne[d] = dims[dims.size() - 1 - d];
          }

          const auto encoding = format::EncodingOfDtype(s_info.dtype);
          if (!encoding) {
            return Fail(Rule::kUnsupported, "unsupported tensor dtype", file_index);
          }
          Tensor t;
          t.dims = dims;
          t.dtype = s_info.dtype;
          t.format.encoding = *encoding;
          t.format.layout = format::Layout::kDense;
          t.format.shape = shape;
          t.part = format::PartRole::kData;
          t.extent.file = file_index;
          t.extent.offset = s_info.offset + (storage_offset * s_info.elem_bytes);
          t.extent.bytes = numel * s_info.elem_bytes;

          auto val = MakeNode(PickleValue::MakeTensor(std::move(t)));
          if (!val) return std::unexpected(val.error());
          if (auto ok = Push(std::move(*val)); !ok) return std::unexpected(ok.error());
        } else if ((*callable)->global().module == "collections" &&
                   (*callable)->global().name == "OrderedDict") {
          auto node = MakeNode(PickleValue::EmptyDict());
          if (!node) return std::unexpected(node.error());
          if (auto ok = Push(std::move(*node)); !ok) return std::unexpected(ok.error());
        } else {
          return Fail(Rule::kUnsupported, "unsupported callable in pickle REDUCE", file_index);
        }
        break;
      }
      case 'b': {  // BUILD
        auto state = Pop();
        if (!state) return std::unexpected(state.error());
        auto obj = Pop();
        if (!obj) return std::unexpected(obj.error());
        if ((*obj)->kind == PickleValue::Kind::kDict) {
          PickleValue* src_dict = nullptr;
          if ((*state)->kind == PickleValue::Kind::kDict) {
            src_dict = state->get();
          } else if ((*state)->kind == PickleValue::Kind::kTuple &&
                     !(*state)->tuple_items().empty() &&
                     (*state)->tuple_items()[0]->kind == PickleValue::Kind::kDict) {
            src_dict = (*state)->tuple_items()[0].get();
          }
          if (src_dict != nullptr) {
            const auto& src_items = src_dict->dict_items();
            if (auto ok = ChargeItems(src_items.size()); !ok) {
              return std::unexpected(ok.error());
            }
            for (const auto& entry : src_items) {
              if (auto ok = ChargeString(entry.first.size()); !ok) {
                return std::unexpected(ok.error());
              }
            }
            auto& dst_items = (*obj)->dict_items();
            if (src_dict == obj->get()) {
              auto copy = src_items;
              dst_items.reserve(dst_items.size() + copy.size());
              for (auto& entry : copy) {
                dst_items.push_back(std::move(entry));
              }
            } else {
              dst_items.reserve(dst_items.size() + src_items.size());
              dst_items.insert(dst_items.end(), src_items.begin(), src_items.end());
            }
          }
        }
        if (auto ok = Push(std::move(*obj)); !ok) return std::unexpected(ok.error());
        break;
      }
      default: {
        return Fail(Rule::kUnsupported, "unsupported pickle opcode", file_index);
      }
    }
  }

parse_complete:
  if (!saw_stop) {
    return Fail(Rule::kContainer, "truncated pickle stream missing STOP opcode", file_index);
  }
  if (stack.empty()) {
    return Fail(Rule::kContainer, "empty pickle stack on completion", file_index);
  }

  std::vector<Tensor> tensors;
  PickleValuePtr root = std::move(stack.back());
  if (root->kind == PickleValue::Kind::kTensor && root->tensor()) {
    root->tensor()->name = "weight";
    tensors.push_back(std::move(*root->tensor()));
  } else if (root->kind == PickleValue::Kind::kDict) {
    auto res = Flatten(root, tensors, file_index);
    if (!res) return std::unexpected(res.error());
  } else {
    return Fail(Rule::kContainer, "root pickle object is neither tensor nor dictionary",
                file_index);
  }

  std::ranges::sort(tensors, [](const Tensor& a, const Tensor& b) {
    if (a.extent.file != b.extent.file) return a.extent.file < b.extent.file;
    if (a.extent.offset != b.extent.offset) return a.extent.offset < b.extent.offset;
    return a.name < b.name;
  });

  return tensors;
}

}  // namespace

std::expected<Checkpoint, Error> ParsePytorchZip(std::span<const std::byte> bytes,
                                                 std::uint32_t file_index) {
  auto entries = ParseZipDirectory(bytes, file_index);
  if (!entries) {
    return std::unexpected(entries.error());
  }

  std::string data_pkl_name;
  for (const auto& [name, entry] : *entries) {
    if (name.ends_with("/data.pkl") || name == "data.pkl") {
      if (!data_pkl_name.empty()) {
        return Fail(Rule::kContainer, "PyTorch zip archive contains multiple data.pkl entries",
                    file_index);
      }
      data_pkl_name = name;
    }
  }

  if (data_pkl_name.empty()) {
    return Fail(Rule::kContainer, "PyTorch zip archive missing data.pkl", file_index);
  }

  std::string prefix;
  if (data_pkl_name.ends_with("/data.pkl")) {
    prefix = data_pkl_name.substr(0, data_pkl_name.size() - 8);  // keeps trailing '/'
  }

  // Check byteorder if present
  auto bo_it = entries->find(prefix + "byteorder");
  if (bo_it != entries->end()) {
    const auto& bo_entry = bo_it->second;
    if (bo_entry.size > 64) {
      return Fail(Rule::kBounds, "PyTorch byteorder entry exceeds maximum size", file_index);
    }
    const auto bo_span = bytes.subspan(bo_entry.offset, bo_entry.size);
    const std::string_view bo(reinterpret_cast<const char*>(bo_span.data()), bo_span.size());
    if (bo.starts_with("big")) {
      return Fail(Rule::kUnsupported, "big-endian PyTorch checkpoints are not supported",
                  file_index);
    }
  }

  constexpr std::uint64_t kMaxPickleBytes = std::uint64_t{64} << 20U;
  const auto& pkl_entry = entries->at(data_pkl_name);
  if (pkl_entry.size > kMaxPickleBytes) {
    return Fail(Rule::kBounds, "PyTorch data.pkl exceeds maximum byte cap", file_index);
  }
  auto tensors = ParsePickleData(bytes.subspan(pkl_entry.offset, pkl_entry.size), prefix, *entries,
                                 file_index);
  if (!tensors) {
    return std::unexpected(tensors.error());
  }

  Checkpoint c;
  c.container = "pytorch_zip";
  c.files.push_back(SourceFile{.name = "memory", .bytes = bytes.size()});
  c.tensors = std::move(*tensors);
  return c;
}

std::expected<Checkpoint, Error> ReadPytorchZipFile(const std::filesystem::path& file) {
  auto opened = OpenCheckpointFile(file, 0);
  if (!opened) {
    return std::unexpected(opened.error());
  }
  if (opened->bytes == 0) {
    return Fail(Rule::kContainer, "empty PyTorch zip archive", 0);
  }

  void* addr = ::mmap(nullptr, opened->bytes, PROT_READ, MAP_SHARED, opened->fd.get(), 0);
  if (addr == MAP_FAILED) {
    return Fail(Rule::kContainer, "mmap failed for PyTorch zip archive", 0);
  }

  const auto span = std::span<const std::byte>(static_cast<const std::byte*>(addr), opened->bytes);
  auto res = ParsePytorchZip(span, 0);
  const auto digest = base::Sha256().Update(span).Finish();
  ::munmap(addr, opened->bytes);

  if (!res) {
    return std::unexpected(res.error());
  }

  res->files[0] = SourceFile{
      .name = file.filename().string(),
      .path = file,
      .bytes = opened->bytes,
      .device = opened->device,
      .inode = opened->inode,
      .parsed = {.bytes = opened->bytes, .sha256 = digest},
  };
  return res;
}

std::expected<Checkpoint, Error> ReadKokoroDirectory(const std::filesystem::path& directory) {
  std::error_code ec;
  std::vector<std::filesystem::path> pth_files;
  std::filesystem::directory_iterator dir_it(directory, ec);
  if (ec) {
    return Fail(Rule::kIo, "cannot list Kokoro directory");
  }
  for (const auto& entry : dir_it) {
    std::error_code item_ec;
    const bool regular = entry.is_regular_file(item_ec);
    if (item_ec) continue;
    if (regular && entry.path().extension() == ".pth") {
      pth_files.push_back(entry.path());
    }
  }
  if (pth_files.empty()) {
    return Fail(Rule::kShards, "no .pth model file found in Kokoro directory");
  }
  if (pth_files.size() > 1) {
    return Fail(Rule::kShards, "multiple .pth model files found in Kokoro directory");
  }
  const std::filesystem::path& model_path = pth_files[0];
  if (!ResolvesInside(directory, model_path)) {
    return Fail(Rule::kEscape, "Kokoro .pth file resolves outside source directory");
  }

  auto model_ckpt = ReadPytorchZipFile(model_path);
  if (!model_ckpt) {
    return std::unexpected(model_ckpt.error());
  }

  Checkpoint c = std::move(*model_ckpt);
  c.architecture = "kokoro";

  // Check for config.json to populate metadata and architecture (fail closed).
  constexpr std::uint64_t kConfigMaxBytes = std::uint64_t{1024} * 1024;
  const auto cfg_path = directory / "config.json";
  std::error_code cfg_ec;
  const auto cfg_status = std::filesystem::symlink_status(cfg_path, cfg_ec);
  if (cfg_ec && cfg_ec != std::errc::no_such_file_or_directory) {
    return Fail(Rule::kIo, "cannot stat Kokoro config.json");
  }
  if (cfg_status.type() != std::filesystem::file_type::not_found) {
    if (!ResolvesInside(directory, cfg_path)) {
      return Fail(Rule::kEscape, "Kokoro config.json resolves outside source directory");
    }
    auto cfg_file = OpenCheckpointFile(cfg_path, kNoItem);
    if (!cfg_file) {
      return std::unexpected(cfg_file.error());
    }
    if (cfg_file->bytes > kConfigMaxBytes) {
      return Fail(Rule::kBounds, "Kokoro config.json exceeds size limit");
    }
    std::string text(static_cast<std::size_t>(cfg_file->bytes), '\0');
    if (auto ok =
            ReadExactly(cfg_file->fd.get(), 0, std::as_writable_bytes(std::span(text)), kNoItem);
        !ok) {
      return std::unexpected(ok.error());
    }
    const auto cfg_digest = base::Sha256().Update(text).Finish();
    auto doc =
        json::Parse(text, json::Limits{.max_bytes = static_cast<std::size_t>(kConfigMaxBytes),
                                       .max_depth = 16,
                                       .max_values = 1024});
    if (!doc || !doc->root().is_object()) {
      return Fail(Rule::kConfig, "Kokoro config.json is malformed");
    }
    std::string model_type;
    bool has_istftnet = false;
    bool has_plbert = false;
    const auto record_scalar = [&](const std::string& k, const json::Value& v) {
      if (const auto iv = v.int64()) {
        c.metadata.push_back({.key = k, .value = *iv});
      } else if (const auto fv = v.float64()) {
        c.metadata.push_back({.key = k, .value = *fv});
      } else if (v.is_string()) {
        c.metadata.push_back({.key = k, .value = std::string(v.string())});
      } else if (v.is_bool()) {
        c.metadata.push_back({.key = k, .value = v.boolean()});
      } else if (v.is_array()) {
        std::vector<std::int64_t> ints;
        bool all_int = true;
        for (std::size_t j = 0; j < v.size(); ++j) {
          if (const auto elem = v.at(j).int64()) {
            ints.push_back(*elem);
          } else {
            all_int = false;
            break;
          }
        }
        if (all_int && !ints.empty()) {
          c.metadata.push_back({.key = k, .value = std::move(ints)});
        }
      }
    };
    for (std::size_t i = 0; i < doc->root().size(); ++i) {
      const auto key = doc->root().key(i);
      const auto val = doc->root().member(i);
      if (key == "model_type" && val.is_string()) {
        if (val.string().size() > kMaxArchitecture || !NoControlCharacters(val.string())) {
          return Fail(Rule::kConfig, "Kokoro config.json has an invalid model_type");
        }
        model_type = std::string(val.string());
      } else if (key == "istftnet" && val.is_object()) {
        has_istftnet = true;
        for (std::size_t j = 0; j < val.size(); ++j) {
          record_scalar("istftnet." + std::string(val.key(j)), val.member(j));
        }
      } else if (key == "plbert" && val.is_object()) {
        has_plbert = true;
        for (std::size_t j = 0; j < val.size(); ++j) {
          record_scalar("plbert." + std::string(val.key(j)), val.member(j));
        }
      } else {
        record_scalar(std::string(key), val);
      }
    }
    std::ranges::sort(c.metadata, {}, &MetaEntry::key);
    if (!model_type.empty()) {
      c.architecture = std::move(model_type);
    } else if (has_istftnet && has_plbert) {
      c.architecture = "kokoro";
    }
    c.files.push_back(SourceFile{
        .name = "config.json",
        .path = cfg_path,
        .bytes = cfg_file->bytes,
        .device = cfg_file->device,
        .inode = cfg_file->inode,
        .parsed = {.bytes = cfg_file->bytes, .sha256 = cfg_digest},
    });
  }

  std::unordered_set<std::string> seen_names;
  for (const auto& t : c.tensors) {
    if (!seen_names.insert(t.name).second) {
      return Fail(Rule::kContainer, "duplicate tensor name in Kokoro directory", t.extent.file);
    }
  }

  // Scan voices/ subfolder if present
  const auto voices_dir = directory / "voices";
  ec.clear();
  if (std::filesystem::is_directory(voices_dir, ec) && !ec) {
    std::vector<std::filesystem::path> voice_paths;
    std::filesystem::directory_iterator v_it(voices_dir, ec);
    if (ec) {
      return Fail(Rule::kIo, "cannot list Kokoro voices directory");
    }
    for (const auto& entry : v_it) {
      std::error_code item_ec;
      const bool regular = entry.is_regular_file(item_ec);
      if (item_ec) continue;
      if (regular && entry.path().extension() == ".pt") {
        voice_paths.push_back(entry.path());
      }
    }
    std::ranges::sort(voice_paths);

    for (const auto& vpath : voice_paths) {
      if (!ResolvesInside(directory, vpath)) {
        return Fail(Rule::kEscape, "Kokoro voice file resolves outside source directory");
      }
      const auto v_file_idx = static_cast<std::uint32_t>(c.files.size());
      auto v_ckpt = ReadPytorchZipFile(vpath);
      if (!v_ckpt) {
        return std::unexpected(v_ckpt.error());
      }
      v_ckpt->files[0].name = "voices/" + vpath.filename().string();
      c.files.push_back(std::move(v_ckpt->files[0]));
      const std::string voice_name = vpath.stem().string();
      for (auto& t : v_ckpt->tensors) {
        t.name = "voices." + voice_name + "." + t.name;
        t.extent.file = v_file_idx;
        if (!seen_names.insert(t.name).second) {
          return Fail(Rule::kContainer, "duplicate voice tensor name in Kokoro directory",
                      v_file_idx);
        }
        c.tensors.push_back(std::move(t));
      }
    }
  }

  std::ranges::sort(c.tensors, [](const Tensor& a, const Tensor& b) {
    if (a.extent.file != b.extent.file) return a.extent.file < b.extent.file;
    if (a.extent.offset != b.extent.offset) return a.extent.offset < b.extent.offset;
    return a.name < b.name;
  });

  return c;
}

}  // namespace llmp::import
