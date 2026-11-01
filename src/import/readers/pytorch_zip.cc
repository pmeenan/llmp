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
#include <unordered_set>
#include <utility>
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

struct ZipEntry {
  std::string name{};
  std::uint64_t offset = 0;
  std::uint64_t size = 0;
};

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
        if (zip64_eocd_offset + 56 <= bytes.size()) {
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
    if (offset + 46 > bytes.size()) {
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

    std::uint64_t uncomp_size = ReadU32Le(cd + 24);
    const std::uint16_t name_len = ReadU16Le(cd + 28);
    const std::uint16_t extra_len = ReadU16Le(cd + 30);
    const std::uint16_t comment_len = ReadU16Le(cd + 32);
    std::uint64_t local_offset = ReadU32Le(cd + 42);

    if (offset + 46 + name_len + extra_len + comment_len > bytes.size()) {
      return Fail(Rule::kContainer, "ZIP entry exceeds Central Directory bounds", file_index);
    }

    const std::string name(reinterpret_cast<const char*>(cd + 46), name_len);

    // Zip64 extra field check
    if (uncomp_size == 0xFFFFFFFFU || local_offset == 0xFFFFFFFFU) {
      std::size_t extra_pos = offset + 46 + name_len;
      const std::size_t extra_end = extra_pos + extra_len;
      while (extra_pos + 4 <= extra_end) {
        const std::uint16_t tag = ReadU16Le(bytes.data() + extra_pos);
        const std::uint16_t field_size = ReadU16Le(bytes.data() + extra_pos + 2);
        extra_pos += 4;
        if (extra_pos + field_size > extra_end) break;
        if (tag == 0x0001U) {
          std::size_t cur = extra_pos;
          if (uncomp_size == 0xFFFFFFFFU && cur + 8 <= extra_pos + field_size) {
            uncomp_size = ReadU64Le(bytes.data() + cur);
            cur += 8;
          }
          if (cur + 8 <= extra_pos + field_size) {
            cur += 8;  // skip compressed size
          }
          if (local_offset == 0xFFFFFFFFU && cur + 8 <= extra_pos + field_size) {
            local_offset = ReadU64Le(bytes.data() + cur);
          }
          break;
        }
        extra_pos += field_size;
      }
    }

    // Path traversal verification
    if (name.starts_with('/') || name.contains("..") || name.contains('\\')) {
      return Fail(Rule::kContainer, "ZIP entry path traversal or invalid path", file_index);
    }

    // Local file header verification
    if (local_offset + 30 > bytes.size()) {
      return Fail(Rule::kContainer, "ZIP local file header exceeds archive bounds", file_index);
    }
    const std::byte* loc = bytes.data() + local_offset;
    if (ReadU32Le(loc) != 0x04034b50U) {
      return Fail(Rule::kContainer, "invalid ZIP local file header signature", file_index);
    }

    const std::uint16_t loc_name_len = ReadU16Le(loc + 26);
    const std::uint16_t loc_extra_len = ReadU16Le(loc + 28);
    const std::uint64_t data_offset = local_offset + 30 + loc_name_len + loc_extra_len;

    if (data_offset > bytes.size() || uncomp_size > bytes.size() - data_offset) {
      return Fail(Rule::kContainer, "ZIP entry payload exceeds archive bounds", file_index);
    }

    entries[name] = ZipEntry{.name = name, .offset = data_offset, .size = uncomp_size};
    offset += 46 + name_len + extra_len + comment_len;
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
  enum class Kind {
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
  Kind kind = Kind::kNone;
  bool bool_val = false;
  std::int64_t int_val = 0;
  std::string str_val{};
  std::string global_module{};
  std::string global_name{};

  // Storage
  std::uint64_t elem_bytes = 0;
  std::string dtype{};
  std::uint64_t storage_offset = 0;
  std::uint64_t storage_size = 0;

  // Tensor
  Tensor tensor{};

  // Tuple
  std::vector<PickleValuePtr> tuple_items{};

  // Dict
  std::vector<std::pair<std::string, PickleValuePtr>> dict_items{};
};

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

std::expected<void, Error> Flatten(const PickleValuePtr& val, std::string prefix,
                                   std::vector<Tensor>& out, std::uint32_t file_index,
                                   std::unordered_set<const PickleValue*>& active) {
  if (!val) return {};
  if (val->kind == PickleValue::Kind::kDict) {
    if (active.contains(val.get())) {
      return Fail(Rule::kContainer, "pytorch_zip: cyclic dictionary in pickle", file_index);
    }
    active.insert(val.get());
    for (const auto& [key, subval] : val->dict_items) {
      std::string name = prefix.empty() ? key : prefix + "." + key;
      auto res = Flatten(subval, std::move(name), out, file_index, active);
      if (!res) return res;
    }
    active.erase(val.get());
  } else if (val->kind == PickleValue::Kind::kTensor) {
    Tensor t = val->tensor;
    t.name = prefix;
    out.push_back(std::move(t));
  }
  return {};
}

// Parses data.pkl using a bounded, non-executing pickle protocol state machine.
std::expected<std::vector<Tensor>, Error> ParsePickleData(
    std::span<const std::byte> pkl_bytes, const std::string& prefix,
    const std::map<std::string, ZipEntry, std::less<>>& entries, std::uint32_t file_index) {
  std::vector<PickleValuePtr> stack;
  std::map<std::uint32_t, PickleValuePtr> memo;
  std::size_t pos = 0;

  auto Pop = [&]() -> std::expected<PickleValuePtr, Error> {
    if (stack.empty()) {
      return Fail(Rule::kContainer, "pickle stack underflow", file_index);
    }
    PickleValuePtr v = std::move(stack.back());
    stack.pop_back();
    return v;
  };

  while (pos < pkl_bytes.size()) {
    const std::uint8_t op = std::to_integer<std::uint8_t>(pkl_bytes[pos++]);
    switch (op) {
      case 0x80: {  // PROTO
        if (pos >= pkl_bytes.size()) {
          return Fail(Rule::kContainer, "truncated PROTO opcode", file_index);
        }
        const std::uint8_t proto = std::to_integer<std::uint8_t>(pkl_bytes[pos++]);
        if (proto < 2 || proto > 5) {
          return Fail(Rule::kUnsupported, "unsupported pickle protocol version", file_index);
        }
        break;
      }
      case '.': {  // STOP
        goto parse_complete;
      }
      case '(': {  // MARK
        stack.push_back(
            std::make_shared<PickleValue>(PickleValue{.kind = PickleValue::Kind::kMark}));
        break;
      }
      case '}': {  // EMPTY_DICT
        stack.push_back(
            std::make_shared<PickleValue>(PickleValue{.kind = PickleValue::Kind::kDict}));
        break;
      }
      case ')': {  // EMPTY_TUPLE
        stack.push_back(
            std::make_shared<PickleValue>(PickleValue{.kind = PickleValue::Kind::kTuple}));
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
        auto dict = std::make_shared<PickleValue>(PickleValue{.kind = PickleValue::Kind::kDict});
        for (std::size_t i = mark_pos + 1; i < stack.size(); i += 2) {
          if (i + 1 >= stack.size()) {
            return Fail(Rule::kContainer, "odd number of elements for DICT", file_index);
          }
          dict->dict_items.push_back({stack[i]->str_val, stack[i + 1]});
        }
        stack.erase(stack.begin() + static_cast<std::ptrdiff_t>(mark_pos), stack.end());
        stack.push_back(std::move(dict));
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
        stack.back()->dict_items.push_back({(*key)->str_val, *val});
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
        for (std::size_t i = mark_pos; i < stack.size(); i += 2) {
          if (i + 1 >= stack.size()) {
            return Fail(Rule::kContainer, "odd number of elements for SETITEMS", file_index);
          }
          stack[dict_idx]->dict_items.push_back({stack[i]->str_val, stack[i + 1]});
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
        auto tuple = std::make_shared<PickleValue>(PickleValue{.kind = PickleValue::Kind::kTuple});
        for (std::size_t i = mark_pos + 1; i < stack.size(); ++i) {
          tuple->tuple_items.push_back(stack[i]);
        }
        stack.erase(stack.begin() + static_cast<std::ptrdiff_t>(mark_pos), stack.end());
        stack.push_back(std::move(tuple));
        break;
      }
      case 0x85: {  // TUPLE1
        auto v = Pop();
        if (!v) return std::unexpected(v.error());
        auto t = std::make_shared<PickleValue>(PickleValue{.kind = PickleValue::Kind::kTuple});
        t->tuple_items.push_back(*v);
        stack.push_back(std::move(t));
        break;
      }
      case 0x86: {  // TUPLE2
        auto v2 = Pop();
        if (!v2) return std::unexpected(v2.error());
        auto v1 = Pop();
        if (!v1) return std::unexpected(v1.error());
        auto t = std::make_shared<PickleValue>(PickleValue{.kind = PickleValue::Kind::kTuple});
        t->tuple_items.push_back(*v1);
        t->tuple_items.push_back(*v2);
        stack.push_back(std::move(t));
        break;
      }
      case 0x87: {  // TUPLE3
        auto v3 = Pop();
        if (!v3) return std::unexpected(v3.error());
        auto v2 = Pop();
        if (!v2) return std::unexpected(v2.error());
        auto v1 = Pop();
        if (!v1) return std::unexpected(v1.error());
        auto t = std::make_shared<PickleValue>(PickleValue{.kind = PickleValue::Kind::kTuple});
        t->tuple_items.push_back(*v1);
        t->tuple_items.push_back(*v2);
        t->tuple_items.push_back(*v3);
        stack.push_back(std::move(t));
        break;
      }
      case 'J': {  // BININT
        if (pos + 4 > pkl_bytes.size()) {
          return Fail(Rule::kContainer, "truncated BININT", file_index);
        }
        const std::int32_t val = ReadI32Le(pkl_bytes.data() + pos);
        pos += 4;
        stack.push_back(std::make_shared<PickleValue>(
            PickleValue{.kind = PickleValue::Kind::kInt, .int_val = val}));
        break;
      }
      case 'K': {  // BININT1
        if (pos >= pkl_bytes.size()) {
          return Fail(Rule::kContainer, "truncated BININT1", file_index);
        }
        const std::int64_t val = std::to_integer<std::uint8_t>(pkl_bytes[pos++]);
        stack.push_back(std::make_shared<PickleValue>(
            PickleValue{.kind = PickleValue::Kind::kInt, .int_val = val}));
        break;
      }
      case 'M': {  // BININT2
        if (pos + 2 > pkl_bytes.size()) {
          return Fail(Rule::kContainer, "truncated BININT2", file_index);
        }
        const std::int64_t val = ReadU16Le(pkl_bytes.data() + pos);
        pos += 2;
        stack.push_back(std::make_shared<PickleValue>(
            PickleValue{.kind = PickleValue::Kind::kInt, .int_val = val}));
        break;
      }
      case 0x8a: {  // LONG1
        if (pos >= pkl_bytes.size()) {
          return Fail(Rule::kContainer, "truncated LONG1", file_index);
        }
        const std::size_t n = std::to_integer<std::uint8_t>(pkl_bytes[pos++]);
        if (pos + n > pkl_bytes.size()) {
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
        stack.push_back(std::make_shared<PickleValue>(
            PickleValue{.kind = PickleValue::Kind::kInt, .int_val = val}));
        break;
      }
      case 0x89: {  // NEWFALSE
        stack.push_back(std::make_shared<PickleValue>(
            PickleValue{.kind = PickleValue::Kind::kBool, .bool_val = false}));
        break;
      }
      case 0x88: {  // NEWTRUE
        stack.push_back(std::make_shared<PickleValue>(
            PickleValue{.kind = PickleValue::Kind::kBool, .bool_val = true}));
        break;
      }
      case 'N': {  // NONE
        stack.push_back(
            std::make_shared<PickleValue>(PickleValue{.kind = PickleValue::Kind::kNone}));
        break;
      }
      case 0x8c: {  // SHORT_BINUNICODE
        if (pos >= pkl_bytes.size()) {
          return Fail(Rule::kContainer, "truncated SHORT_BINUNICODE", file_index);
        }
        const std::size_t n = std::to_integer<std::uint8_t>(pkl_bytes[pos++]);
        if (pos + n > pkl_bytes.size()) {
          return Fail(Rule::kContainer, "truncated SHORT_BINUNICODE payload", file_index);
        }
        std::string s(reinterpret_cast<const char*>(pkl_bytes.data() + pos), n);
        pos += n;
        stack.push_back(std::make_shared<PickleValue>(
            PickleValue{.kind = PickleValue::Kind::kString, .str_val = std::move(s)}));
        break;
      }
      case 'X': {  // BINUNICODE
        if (pos + 4 > pkl_bytes.size()) {
          return Fail(Rule::kContainer, "truncated BINUNICODE", file_index);
        }
        const std::size_t n = ReadU32Le(pkl_bytes.data() + pos);
        pos += 4;
        if (pos + n > pkl_bytes.size()) {
          return Fail(Rule::kContainer, "truncated BINUNICODE payload", file_index);
        }
        std::string s(reinterpret_cast<const char*>(pkl_bytes.data() + pos), n);
        pos += n;
        stack.push_back(std::make_shared<PickleValue>(
            PickleValue{.kind = PickleValue::Kind::kString, .str_val = std::move(s)}));
        break;
      }
      case 'U': {  // SHORT_BINSTRING
        if (pos >= pkl_bytes.size()) {
          return Fail(Rule::kContainer, "truncated SHORT_BINSTRING", file_index);
        }
        const std::size_t n = std::to_integer<std::uint8_t>(pkl_bytes[pos++]);
        if (pos + n > pkl_bytes.size()) {
          return Fail(Rule::kContainer, "truncated SHORT_BINSTRING payload", file_index);
        }
        std::string s(reinterpret_cast<const char*>(pkl_bytes.data() + pos), n);
        pos += n;
        stack.push_back(std::make_shared<PickleValue>(
            PickleValue{.kind = PickleValue::Kind::kString, .str_val = std::move(s)}));
        break;
      }
      case 'T': {  // BINSTRING
        if (pos + 4 > pkl_bytes.size()) {
          return Fail(Rule::kContainer, "truncated BINSTRING", file_index);
        }
        const std::size_t n = ReadU32Le(pkl_bytes.data() + pos);
        pos += 4;
        if (pos + n > pkl_bytes.size()) {
          return Fail(Rule::kContainer, "truncated BINSTRING payload", file_index);
        }
        std::string s(reinterpret_cast<const char*>(pkl_bytes.data() + pos), n);
        pos += n;
        stack.push_back(std::make_shared<PickleValue>(
            PickleValue{.kind = PickleValue::Kind::kString, .str_val = std::move(s)}));
        break;
      }
      case 'q': {  // BINPUT
        if (pos >= pkl_bytes.size()) {
          return Fail(Rule::kContainer, "truncated BINPUT", file_index);
        }
        const std::uint8_t idx = std::to_integer<std::uint8_t>(pkl_bytes[pos++]);
        if (stack.empty()) {
          return Fail(Rule::kContainer, "BINPUT with empty stack", file_index);
        }
        memo[idx] = stack.back();
        break;
      }
      case 'r': {  // LONG_BINPUT
        if (pos + 4 > pkl_bytes.size()) {
          return Fail(Rule::kContainer, "truncated LONG_BINPUT", file_index);
        }
        const std::uint32_t idx = ReadU32Le(pkl_bytes.data() + pos);
        pos += 4;
        if (stack.empty()) {
          return Fail(Rule::kContainer, "LONG_BINPUT with empty stack", file_index);
        }
        memo[idx] = stack.back();
        break;
      }
      case 0x94: {  // MEMOIZE
        if (stack.empty()) {
          return Fail(Rule::kContainer, "MEMOIZE with empty stack", file_index);
        }
        memo[static_cast<std::uint32_t>(memo.size())] = stack.back();
        break;
      }
      case 'h': {  // BINGET
        if (pos >= pkl_bytes.size()) {
          return Fail(Rule::kContainer, "truncated BINGET", file_index);
        }
        const std::uint8_t idx = std::to_integer<std::uint8_t>(pkl_bytes[pos++]);
        auto it = memo.find(idx);
        if (it == memo.end()) {
          return Fail(Rule::kContainer, "BINGET index not found in memo", file_index);
        }
        stack.push_back(it->second);
        break;
      }
      case 'j': {  // LONG_BINGET
        if (pos + 4 > pkl_bytes.size()) {
          return Fail(Rule::kContainer, "truncated LONG_BINGET", file_index);
        }
        const std::uint32_t idx = ReadU32Le(pkl_bytes.data() + pos);
        pos += 4;
        auto it = memo.find(idx);
        if (it == memo.end()) {
          return Fail(Rule::kContainer, "LONG_BINGET index not found in memo", file_index);
        }
        stack.push_back(it->second);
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
        stack.push_back(std::make_shared<PickleValue>(PickleValue{
            .kind = PickleValue::Kind::kGlobal,
            .global_module = std::move(*mod),
            .global_name = std::move(*name),
        }));
        break;
      }
      case 0x93: {  // STACK_GLOBAL
        auto name = Pop();
        if (!name) return std::unexpected(name.error());
        auto mod = Pop();
        if (!mod) return std::unexpected(mod.error());
        if (!IsAllowlistedGlobal((*mod)->str_val, (*name)->str_val)) {
          return Fail(Rule::kUnsupported, "PyTorch pickle references a non-allowlisted global",
                      file_index);
        }
        stack.push_back(std::make_shared<PickleValue>(PickleValue{
            .kind = PickleValue::Kind::kGlobal,
            .global_module = std::move((*mod)->str_val),
            .global_name = std::move((*name)->str_val),
        }));
        break;
      }
      case 'Q': {  // BINPERSID
        auto pid = Pop();
        if (!pid) return std::unexpected(pid.error());
        if ((*pid)->kind != PickleValue::Kind::kTuple || (*pid)->tuple_items.size() != 5) {
          return Fail(Rule::kContainer, "invalid persistent id tuple structure", file_index);
        }
        if ((*pid)->tuple_items[0]->str_val != "storage") {
          return Fail(Rule::kContainer, "persistent id is not a storage reference", file_index);
        }
        const auto& sclass = (*pid)->tuple_items[1];
        if (sclass->kind != PickleValue::Kind::kGlobal || sclass->global_module != "torch") {
          return Fail(Rule::kContainer, "invalid storage class in persistent id", file_index);
        }
        auto sinfo = StorageInfo(sclass->global_name);
        if (!sinfo) {
          return Fail(Rule::kUnsupported, "unsupported storage class in persistent id", file_index);
        }
        const std::string& key = (*pid)->tuple_items[2]->str_val;
        const std::int64_t numel_raw = (*pid)->tuple_items[4]->int_val;
        if (numel_raw < 0) {
          return Fail(Rule::kBounds, "negative storage numel", file_index);
        }
        const std::uint64_t numel = static_cast<std::uint64_t>(numel_raw);

        const std::string entry_name = prefix + "data/" + key;
        auto it = entries.find(entry_name);
        if (it == entries.end()) {
          return Fail(Rule::kContainer, "storage payload entry not found in zip archive",
                      file_index);
        }
        if (it->second.size != numel * sinfo->elem_bytes) {
          return Fail(Rule::kContainer, "storage entry size mismatch with numel", file_index);
        }

        auto s = std::make_shared<PickleValue>(PickleValue{
            .kind = PickleValue::Kind::kStorage,
            .elem_bytes = sinfo->elem_bytes,
            .dtype = std::string(sinfo->dtype),
            .storage_offset = it->second.offset,
            .storage_size = it->second.size,
        });
        stack.push_back(std::move(s));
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
        if ((*callable)->global_module == "torch._utils" &&
            ((*callable)->global_name == "_rebuild_tensor_v2" ||
             (*callable)->global_name == "_rebuild_tensor")) {
          if ((*args)->kind != PickleValue::Kind::kTuple || (*args)->tuple_items.size() < 4) {
            return Fail(Rule::kContainer, "invalid args tuple for _rebuild_tensor", file_index);
          }
          const auto& storage = (*args)->tuple_items[0];
          if (storage->kind != PickleValue::Kind::kStorage) {
            return Fail(Rule::kContainer, "_rebuild_tensor arg 0 is not Storage", file_index);
          }
          const std::int64_t offset_raw = (*args)->tuple_items[1]->int_val;
          if (offset_raw < 0) {
            return Fail(Rule::kBounds, "negative tensor storage offset", file_index);
          }
          const std::uint64_t storage_offset = static_cast<std::uint64_t>(offset_raw);

          const auto& size_tup = (*args)->tuple_items[2];
          const auto& stride_tup = (*args)->tuple_items[3];
          if (size_tup->kind != PickleValue::Kind::kTuple ||
              stride_tup->kind != PickleValue::Kind::kTuple) {
            return Fail(Rule::kContainer, "size or stride is not a tuple", file_index);
          }

          std::vector<std::uint64_t> dims;
          if (size_tup->tuple_items.empty()) {
            dims = {1};  // 0-D scalar tensor represented as 1D [1]
          } else {
            for (const auto& d : size_tup->tuple_items) {
              if (d->int_val <= 0) {
                return Fail(Rule::kContainer, "non-positive dimension in PyTorch tensor",
                            file_index);
              }
              dims.push_back(static_cast<std::uint64_t>(d->int_val));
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
          if (stride_tup->tuple_items.size() != size_tup->tuple_items.size()) {
            return Fail(Rule::kContainer, "pytorch_zip: tensor size and stride rank mismatch",
                        file_index);
          }
          std::uint64_t stride_mult = 1;
          for (std::size_t d = size_tup->tuple_items.size(); d-- > 0;) {
            const std::uint64_t s_dim =
                static_cast<std::uint64_t>(size_tup->tuple_items[d]->int_val);
            const std::int64_t s_stride_raw = stride_tup->tuple_items[d]->int_val;
            if (s_stride_raw < 0) {
              return Fail(Rule::kContainer, "negative stride in PyTorch tensor", file_index);
            }
            const std::uint64_t s_stride = static_cast<std::uint64_t>(s_stride_raw);
            if (s_dim > 1 && s_stride != stride_mult) {
              return Fail(Rule::kUnsupported, "non-contiguous PyTorch tensor layout not supported",
                          file_index);
            }
            stride_mult *= s_dim;
          }

          std::uint64_t numel = 1;
          for (const auto d : dims) {
            if (__builtin_mul_overflow(numel, d, &numel)) {
              return Fail(Rule::kBounds, "tensor dimensions overflow element count", file_index);
            }
          }

          if (storage_offset + numel > storage->storage_size / storage->elem_bytes) {
            return Fail(Rule::kBounds, "tensor extent exceeds storage bounds", file_index);
          }

          auto shape = format::ShapeOf(dims);
          if (!shape) {
            return Fail(Rule::kContainer, "invalid tensor dimensions for Shape", file_index);
          }

          Tensor t;
          t.dims = dims;
          t.dtype = storage->dtype;
          t.format.encoding = *format::EncodingOfDtype(t.dtype);
          t.format.layout = format::Layout::kDense;
          t.format.shape = *shape;
          t.part = format::PartRole::kData;
          t.extent.file = file_index;
          t.extent.offset = storage->storage_offset + storage_offset * storage->elem_bytes;
          t.extent.bytes = numel * storage->elem_bytes;

          auto val = std::make_shared<PickleValue>(
              PickleValue{.kind = PickleValue::Kind::kTensor, .tensor = std::move(t)});
          stack.push_back(std::move(val));
        } else if ((*callable)->global_module == "collections" &&
                   (*callable)->global_name == "OrderedDict") {
          stack.push_back(
              std::make_shared<PickleValue>(PickleValue{.kind = PickleValue::Kind::kDict}));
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
          if ((*state)->kind == PickleValue::Kind::kDict) {
            (*obj)->dict_items.insert((*obj)->dict_items.end(),
                                      std::make_move_iterator((*state)->dict_items.begin()),
                                      std::make_move_iterator((*state)->dict_items.end()));
          } else if ((*state)->kind == PickleValue::Kind::kTuple &&
                     !(*state)->tuple_items.empty() &&
                     (*state)->tuple_items[0]->kind == PickleValue::Kind::kDict) {
            (*obj)->dict_items.insert(
                (*obj)->dict_items.end(),
                std::make_move_iterator((*state)->tuple_items[0]->dict_items.begin()),
                std::make_move_iterator((*state)->tuple_items[0]->dict_items.end()));
          }
        }
        stack.push_back(std::move(*obj));
        break;
      }
      default: {
        return Fail(Rule::kUnsupported, "unsupported pickle opcode", file_index);
      }
    }
  }

parse_complete:
  if (stack.empty()) {
    return Fail(Rule::kContainer, "empty pickle stack on completion", file_index);
  }

  std::vector<Tensor> tensors;
  PickleValuePtr root = std::move(stack.back());
  if (root->kind == PickleValue::Kind::kTensor) {
    root->tensor.name = "weight";
    tensors.push_back(std::move(root->tensor));
  } else if (root->kind == PickleValue::Kind::kDict) {
    std::unordered_set<const PickleValue*> active;
    auto res = Flatten(root, "", tensors, file_index, active);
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
      data_pkl_name = name;
      break;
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
    std::string bo(reinterpret_cast<const char*>(bytes.data() + bo_entry.offset), bo_entry.size);
    if (bo.starts_with("big")) {
      return Fail(Rule::kUnsupported, "big-endian PyTorch checkpoints are not supported",
                  file_index);
    }
  }

  const auto& pkl_entry = entries->at(data_pkl_name);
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

  auto res = ParsePytorchZip(
      std::span<const std::byte>(static_cast<const std::byte*>(addr), opened->bytes), 0);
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
  };
  return res;
}

std::expected<Checkpoint, Error> ReadKokoroDirectory(const std::filesystem::path& directory) {
  std::filesystem::path model_path = directory / "kokoro-v1_0.pth";
  std::error_code ec;
  if (!std::filesystem::exists(model_path, ec)) {
    model_path = directory / "model.pth";
    if (!std::filesystem::exists(model_path, ec)) {
      bool found = false;
      for (const auto& entry : std::filesystem::directory_iterator(directory, ec)) {
        if (entry.is_regular_file() && entry.path().extension() == ".pth") {
          model_path = entry.path();
          found = true;
          break;
        }
      }
      if (!found) {
        return Fail(Rule::kShards, "no .pth model file found in Kokoro directory");
      }
    }
  }

  auto model_ckpt = ReadPytorchZipFile(model_path);
  if (!model_ckpt) {
    return std::unexpected(model_ckpt.error());
  }

  Checkpoint c = std::move(*model_ckpt);
  c.architecture = "kokoro";

  // Check for config.json to populate metadata
  auto cfg_file = OpenCheckpointFileIfPresent(directory / "config.json", kNoItem);
  if (cfg_file && *cfg_file) {
    std::string text(static_cast<std::size_t>((*cfg_file)->bytes), '\0');
    if (auto ok = ReadExactly((*cfg_file)->fd.get(), 0, std::as_writable_bytes(std::span(text)), 0);
        ok) {
      if (auto doc = json::Parse(
              text, json::Limits{.max_bytes = 1024 * 1024, .max_depth = 16, .max_values = 1024});
          doc) {
        for (std::size_t i = 0; i < doc->root().size(); ++i) {
          const auto key = doc->root().key(i);
          const auto val = doc->root().member(i);
          if (val.is_integer()) {
            c.metadata.push_back({.key = std::string(key), .value = *val.int64()});
          } else if (val.is_number()) {
            c.metadata.push_back({.key = std::string(key), .value = *val.float64()});
          } else if (val.is_string()) {
            c.metadata.push_back({.key = std::string(key), .value = std::string(val.string())});
          } else if (val.is_bool()) {
            c.metadata.push_back({.key = std::string(key), .value = val.boolean()});
          }
        }
      }
    }
  }

  // Scan voices/ subfolder if present
  const auto voices_dir = directory / "voices";
  if (std::filesystem::is_directory(voices_dir, ec)) {
    std::vector<std::filesystem::path> voice_paths;
    for (const auto& entry : std::filesystem::directory_iterator(voices_dir, ec)) {
      if (entry.is_regular_file() && entry.path().extension() == ".pt") {
        voice_paths.push_back(entry.path());
      }
    }
    std::ranges::sort(voice_paths);

    for (const auto& vpath : voice_paths) {
      const auto v_file_idx = static_cast<std::uint32_t>(c.files.size());
      auto v_ckpt = ReadPytorchZipFile(vpath);
      if (!v_ckpt) {
        return std::unexpected(v_ckpt.error());
      }
      c.files.push_back(std::move(v_ckpt->files[0]));
      const std::string voice_name = vpath.stem().string();
      for (auto& t : v_ckpt->tensors) {
        t.name = "voices." + voice_name + ".weight";
        t.extent.file = v_file_idx;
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
