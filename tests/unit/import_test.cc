// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The general GGUF header parser (base/gguf.h) and the importer's container
// readers (import/) on checkpoints built here: every value type, the
// tensor formats, extents and metadata each reader gives, the mapping
// source a Gemma 2 checkpoint makes, and a refusal for each rule: every
// truncation, counts and lengths past the bytes or the caps, offsets that
// overlap, leave gaps, run past the file or break the alignment, unknown
// types and dtypes, duplicate and ill-formed names, nesting, split and
// shard sets that disagree, the quantizations, and paths others could
// change.

#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include "base/gguf.h"
#include "base/sha256.h"
#include "components/step.h"
#include "expected_error.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "import/checkpoint.h"
#include "import/error.h"
#include "import/files.h"
#include "import/normalize.h"
#include "import/reader.h"
#include "import/readers/gguf.h"
#include "import/readers/hf_quant.h"
#include "import/readers/pytorch_zip.h"
#include "import/readers/safetensors.h"
#include "import/route.h"
#include "import_fixtures.h"
#include "spec/mapping.h"
#include "spec/spec.h"

namespace llmp::import {
namespace {

namespace gg = base::gguf;
using format::Encoding;
using format::Layout;
using format::PartRole;
using test_support::Failed;
using namespace fixtures;  // NOLINT(google-build-using-namespace): the tests' builders

// GGML type numbers (ggml.h at the pin).
constexpr std::uint32_t kF32 = 0;
constexpr std::uint32_t kF16 = 1;
constexpr std::uint32_t kQ8_0 = 8;
constexpr std::uint32_t kQ4_K = 12;
constexpr std::uint32_t kBF16 = 30;
constexpr std::uint32_t kNvfp4 = 40;

std::vector<std::byte> StringBytes(std::string_view s) {
  std::vector<std::byte> out;
  Append(out, s.size(), 8);
  AppendText(out, s);
  return out;
}

// A tensor's bytes by the size rule (GGML's nbytes).
std::uint64_t GgmlBytes(std::uint32_t type, const std::vector<std::uint64_t>& ne) {
  const auto shape = format::ShapeOf(ne);
  for (const format::EncodingInfo& info : format::Encodings()) {
    if (shape && info.ggml && info.ggml->type == type) {
      format::TensorFormat f{.encoding = info.id, .shape = *shape};
      if (info.quantized) {
        f.layout = info.id == Encoding::kNvfp4 ? Layout::kGgmlNvfp4Blocks : Layout::kGgmlBlocks;
      }
      const auto parts = format::PartsOf(f);
      return parts ? (*parts)[0].bytes : 0;
    }
  }
  return 0;
}

// A GGUF file built key by key and tensor by tensor; its tensors' data
// packed as gguf.cpp writes it, each padded to the alignment.
class Gguf {
 public:
  explicit Gguf(std::string_view arch = "test") { Str("general.architecture", arch); }

  // A key/value of any type number, the format's or not.
  Gguf& KvRaw(std::string_view key, std::uint32_t type, const std::vector<std::byte>& payload) {
    std::vector<std::byte> kv = StringBytes(key);
    Append(kv, type, 4);
    kv.insert(kv.end(), payload.begin(), payload.end());
    kvs_.push_back(std::move(kv));
    return *this;
  }
  Gguf& Kv(std::string_view key, gg::Type type, const std::vector<std::byte>& payload) {
    return KvRaw(key, static_cast<std::uint32_t>(type), payload);
  }
  Gguf& U8(std::string_view key, std::uint8_t v) { return Kv(key, gg::Type::kU8, Le(v, 1)); }
  Gguf& U16(std::string_view key, std::uint16_t v) { return Kv(key, gg::Type::kU16, Le(v, 2)); }
  Gguf& U32(std::string_view key, std::uint32_t v) { return Kv(key, gg::Type::kU32, Le(v, 4)); }
  Gguf& I32(std::string_view key, std::int32_t v) {
    return Kv(key, gg::Type::kI32, Le(static_cast<std::uint32_t>(v), 4));
  }
  Gguf& U64(std::string_view key, std::uint64_t v) { return Kv(key, gg::Type::kU64, Le(v, 8)); }
  Gguf& F32(std::string_view key, float v) {
    return Kv(key, gg::Type::kF32, Le(std::bit_cast<std::uint32_t>(v), 4));
  }
  Gguf& Bool(std::string_view key, std::uint8_t v) { return Kv(key, gg::Type::kBool, Le(v, 1)); }
  Gguf& Str(std::string_view key, std::string_view v) {
    return Kv(key, gg::Type::kString, StringBytes(v));
  }
  Gguf& ArrayRaw(std::string_view key, std::uint32_t element, std::uint64_t count,
                 const std::vector<std::byte>& elements) {
    std::vector<std::byte> payload = Le(element, 4);
    Append(payload, count, 8);
    payload.insert(payload.end(), elements.begin(), elements.end());
    return Kv(key, gg::Type::kArray, payload);
  }
  Gguf& Array(std::string_view key, gg::Type element, std::uint64_t count,
              const std::vector<std::byte>& elements) {
    return ArrayRaw(key, static_cast<std::uint32_t>(element), count, elements);
  }
  Gguf& Strings(std::string_view key, const std::vector<std::string>& values) {
    std::vector<std::byte> elements;
    for (const std::string& v : values) {
      const auto s = StringBytes(v);
      elements.insert(elements.end(), s.begin(), s.end());
    }
    return Array(key, gg::Type::kString, values.size(), elements);
  }
  Gguf& Remove(std::string_view key) {
    std::erase_if(kvs_, [&](const std::vector<std::byte>& kv) {
      const auto s = StringBytes(key);
      return kv.size() >= s.size() && std::equal(s.begin(), s.end(), kv.begin());
    });
    return *this;
  }

  Gguf& Tensor(std::string name, std::uint32_t type, std::vector<std::uint64_t> ne,
               std::optional<std::uint64_t> offset = std::nullopt) {
    tensors_.push_back(
        {.name = std::move(name), .type = type, .ne = std::move(ne), .offset = offset});
    return *this;
  }

  Gguf& Version(std::uint32_t v) {
    version_ = v;
    return *this;
  }
  Gguf& Counts(std::optional<std::uint64_t> keys, std::optional<std::uint64_t> tensors) {
    keys_ = keys;
    count_ = tensors;
    return *this;
  }
  Gguf& Alignment(std::uint64_t a) {
    alignment_ = a;
    return *this;
  }

  // The file; `final_pad`: the last tensor's padding written; `extra`
  // bytes appended.
  std::vector<std::byte> Build(bool final_pad = true, std::size_t extra = 0) const {
    std::vector<std::byte> out;
    AppendText(out, "GGUF");
    Append(out, version_, 4);
    Append(out, count_.value_or(tensors_.size()), 8);
    Append(out, keys_.value_or(kvs_.size()), 8);
    for (const auto& kv : kvs_) {
      out.insert(out.end(), kv.begin(), kv.end());
    }
    std::uint64_t next = 0;
    std::vector<std::uint64_t> sizes;
    for (const TensorSpec& t : tensors_) {
      const auto name = StringBytes(t.name);
      out.insert(out.end(), name.begin(), name.end());
      Append(out, t.ne.size(), 4);
      for (const std::uint64_t n : t.ne) {
        Append(out, n, 8);
      }
      Append(out, t.type, 4);
      Append(out, t.offset.value_or(next), 8);
      const std::uint64_t bytes = GgmlBytes(t.type, t.ne);
      sizes.push_back(bytes);
      next += Padded(bytes);
    }
    out.resize(Padded(out.size()));
    for (std::size_t i = 0; i < sizes.size(); ++i) {
      // A tensor larger than any test writes (one past the file's end) is
      // left short.
      for (std::uint64_t b = 0; b < std::min<std::uint64_t>(sizes[i], kMaxData); ++b) {
        out.push_back(static_cast<std::byte>(((i * 31) + b) & 0xFFU));
      }
      if (final_pad || i + 1 < sizes.size()) {
        out.resize(Padded(out.size()));
      }
    }
    out.resize(out.size() + extra, std::byte{0x5A});
    return out;
  }

 private:
  static constexpr std::uint64_t kMaxData = std::uint64_t{1} << 20U;
  struct TensorSpec {
    std::string name;
    std::uint32_t type = 0;
    std::vector<std::uint64_t> ne;
    std::optional<std::uint64_t> offset;
  };
  std::uint64_t Padded(std::uint64_t n) const {
    return (n + alignment_ - 1) / alignment_ * alignment_;
  }

  std::vector<std::vector<std::byte>> kvs_;
  std::vector<TensorSpec> tensors_;
  std::uint32_t version_ = 3;
  std::optional<std::uint64_t> keys_;
  std::optional<std::uint64_t> count_;
  std::uint64_t alignment_ = 32;
};

std::optional<gg::Fault> FaultOf(const std::expected<gg::Header, gg::Error>& r) {
  return Failed(r, &gg::Error::fault);
}

// ---------------------------------------------------------------- base/gguf

TEST(BaseGgufTest, ParsesEveryValueTypeAndTensorInfo) {
  std::vector<std::byte> u16s = Le(7, 2);
  Append(u16s, 65535, 2);
  std::vector<std::byte> f64s = Le(std::bit_cast<std::uint64_t>(-2.5), 8);
  const auto file = Gguf()
                        .U8("u8", 200)
                        .Kv("i8", gg::Type::kI8, Le(0xFF, 1))
                        .U16("u16", 65535)
                        .Kv("i16", gg::Type::kI16, Le(0x8000, 2))
                        .U32("u32", 4000000000U)
                        .I32("i32", -5)
                        .F32("f32", 0.5F)
                        .Bool("bool", 1)
                        .U64("u64", std::numeric_limits<std::uint64_t>::max())
                        .Kv("i64", gg::Type::kI64, Le(static_cast<std::uint64_t>(-9), 8))
                        .Kv("f64", gg::Type::kF64, Le(std::bit_cast<std::uint64_t>(1e300), 8))
                        .Array("u16s", gg::Type::kU16, 2, u16s)
                        .Array("f64s", gg::Type::kF64, 1, f64s)
                        .Array("bools", gg::Type::kBool, 2, {std::byte{0}, std::byte{1}})
                        .Array("empty", gg::Type::kString, 0, {})
                        .Strings("words", {"a", "", "\xC3\xA9"})
                        .Tensor("t", kF32, {3, 2})
                        .Build();
  const auto header = gg::Parse(file);
  ASSERT_TRUE(header.has_value()) << header.error().ToString();
  EXPECT_EQ(header->version, 3U);
  ASSERT_EQ(header->metadata.size(), 17U);
  const auto value = [&](std::string_view key) {
    const gg::KeyValue* kv = header->Find(key);
    EXPECT_NE(kv, nullptr) << key;
    return kv;
  };
  EXPECT_EQ(gg::SignedValue(gg::Type::kU8, gg::ScalarBits(*value("u8"))), 200);
  EXPECT_EQ(gg::SignedValue(gg::Type::kI8, gg::ScalarBits(*value("i8"))), -1);
  EXPECT_EQ(gg::SignedValue(gg::Type::kU16, gg::ScalarBits(*value("u16"))), 65535);
  EXPECT_EQ(gg::SignedValue(gg::Type::kI16, gg::ScalarBits(*value("i16"))), -32768);
  EXPECT_EQ(gg::SignedValue(gg::Type::kU32, gg::ScalarBits(*value("u32"))), 4000000000LL);
  EXPECT_EQ(gg::SignedValue(gg::Type::kI32, gg::ScalarBits(*value("i32"))), -5);
  EXPECT_EQ(gg::FloatValue(gg::Type::kF32, gg::ScalarBits(*value("f32"))), 0.5);
  EXPECT_EQ(gg::ScalarBits(*value("bool")), 1U);
  EXPECT_EQ(gg::SignedValue(gg::Type::kU64, gg::ScalarBits(*value("u64"))), std::nullopt);
  EXPECT_EQ(gg::SignedValue(gg::Type::kI64, gg::ScalarBits(*value("i64"))), -9);
  EXPECT_EQ(gg::FloatValue(gg::Type::kF64, gg::ScalarBits(*value("f64"))), 1e300);
  const gg::KeyValue& u16_list = *value("u16s");
  EXPECT_EQ(u16_list.element, gg::Type::kU16);
  EXPECT_EQ(u16_list.count, 2U);
  EXPECT_EQ(gg::ElementBits(u16_list, 1), 65535U);
  EXPECT_EQ(gg::FloatValue(gg::Type::kF64, gg::ElementBits(*value("f64s"), 0)), -2.5);
  std::vector<std::string> words;
  gg::ForEachString(*value("words"), [&](std::string_view s) { words.emplace_back(s); });
  EXPECT_EQ(words, (std::vector<std::string>{"a", "", "\xC3\xA9"}));
  EXPECT_EQ(value("empty")->count, 0U);
  ASSERT_EQ(header->tensors.size(), 1U);
  EXPECT_EQ(header->tensors[0].name, "t");
  EXPECT_EQ(header->tensors[0].dims, 2U);
  EXPECT_EQ(header->tensors[0].ne, (std::array<std::uint64_t, 4>{3, 2, 1, 1}));
  EXPECT_EQ(header->tensors[0].type, kF32);
  EXPECT_EQ(header->tensors[0].offset, 0U);
  EXPECT_LE(header->end, file.size());
  // Version 2 has version 3's layout.
  EXPECT_TRUE(gg::Parse(Gguf().Version(2).Build()).has_value());
}

TEST(BaseGgufTest, EveryTruncationIsTruncated) {
  std::vector<std::byte> u32s = Le(1, 4);
  Append(u32s, 2, 4);
  const auto file = Gguf()
                        .U32("general.alignment", 32)
                        .Strings("tokens", {"x", "yy"})
                        .Array("ids", gg::Type::kU32, 2, u32s)
                        .Tensor("a", kQ8_0, {32, 2})
                        .Tensor("b", kF32, {4})
                        .Build();
  const auto header = gg::Parse(file);
  ASSERT_TRUE(header.has_value());
  for (std::size_t n = 0; n < header->end; ++n) {
    EXPECT_EQ(FaultOf(gg::Parse(View(file).first(n))), gg::Fault::kTruncated) << n;
  }
}

TEST(BaseGgufTest, RefusesEachFault) {
  using enum gg::Fault;
  auto bad_magic = Gguf().Build();
  bad_magic[0] = std::byte{'X'};
  EXPECT_EQ(FaultOf(gg::Parse(bad_magic)), kMalformed);
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().Version(1).Build())), kMalformed);
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().Version(4).Build())), kMalformed);
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().Version(0x03000000).Build())), kMalformed);  // big endian
  // Counts past the limits, before anything is read or reserved.
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().Counts((std::uint64_t{1} << 16U) + 1, 0).Build())), kBounds);
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().Counts(1, (std::uint64_t{1} << 20U) + 1).Build())), kBounds);
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().Counts(std::uint64_t{1} << 40U, 0).Build())), kBounds);
  // Counts the bytes cannot hold.
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().Alignment(1).Counts(60000, 0).Build())), kTruncated);
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().Alignment(1).Counts(1, 1000000).Build())), kTruncated);
  // Keys.
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().U32("", 1).Build())), kName);
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().U32("a\xFF", 1).Build())), kName);
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().U32("\xC3", 1).Build())), kName);  // a cut sequence
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().U32(std::string(70000, 'k'), 1).Build())), kName);
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().U32("k", 1).U32("k", 2).Build())), kDuplicate);
  // Values.
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().KvRaw("k", 13, Le(0, 8)).Build())), kMalformed);
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().Bool("k", 2).Build())), kMalformed);
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().Array("k", gg::Type::kBool, 1, {std::byte{3}}).Build())),
            kMalformed);
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().Array("k", gg::Type::kArray, 0, {}).Build())), kMalformed);
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().ArrayRaw("k", 99, 0, {}).Build())), kMalformed);
  EXPECT_EQ(
      FaultOf(gg::Parse(Gguf().Array("k", gg::Type::kU64, std::uint64_t{1} << 60U, {}).Build())),
      kTruncated);
  EXPECT_EQ(
      FaultOf(gg::Parse(Gguf().Array("k", gg::Type::kString, std::uint64_t{1} << 60U, {}).Build())),
      kTruncated);
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().Kv("k", gg::Type::kString, Le(~std::uint64_t{0}, 8)).Build())),
            kTruncated);
  // Per-string and per-array limits.
  const gg::Limits tight{.max_string_bytes = 4, .max_array_elements = 2};
  EXPECT_TRUE(gg::Parse(Gguf().Str("k", "abcd").Strings("l", {"a", "b"}).Build(), tight));
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().Str("k", "abcde").Build(), tight)), kBounds);
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().Strings("k", {"a", "b", "c"}).Build(), tight)), kBounds);
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().Strings("k", {"abcde"}).Build(), tight)), kBounds);
  // Tensor infos.
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().Tensor("t", kF32, {1, 1, 1, 1, 1}).Build())), kMalformed);
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().Tensor("t", kF32, {std::uint64_t{1} << 63U}).Build())),
            kMalformed);
  EXPECT_EQ(
      FaultOf(gg::Parse(
          Gguf().Tensor("t", kF32, {std::uint64_t{1} << 32U, std::uint64_t{1} << 32U}).Build())),
      kMalformed);
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().Tensor("", kF32, {1}).Build())), kName);
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().Tensor("t\x80", kF32, {1}).Build())), kName);
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().Tensor(std::string(64, 'n'), kF32, {1}).Build())), kName);
  EXPECT_TRUE(gg::Parse(Gguf().Tensor(std::string(63, 'n'), kF32, {1}).Build()).has_value());
  EXPECT_EQ(FaultOf(gg::Parse(Gguf().Tensor("t", kF32, {1}).Tensor("t", kF32, {1}).Build())),
            kDuplicate);
}

// ---------------------------------------------------------------- GGUF reader

template <typename T>
const T* Get(const Checkpoint& c, std::string_view key) {
  const MetaValue* v = c.FindValue(key);
  return v == nullptr ? nullptr : std::get_if<T>(v);
}

TEST(ImportGgufTest, ReadsTensorsAndMetadata) {
  std::vector<std::byte> u64s = Le(1, 8);
  Append(u64s, std::numeric_limits<std::uint64_t>::max(), 8);
  std::vector<std::byte> i32s = Le(3, 4);
  Append(i32s, static_cast<std::uint32_t>(-4), 4);
  const auto file = Gguf()
                        .U32("test.block_count", 2)
                        .F32("test.eps", 1e-6F)
                        .Bool("test.flag", 1)
                        .Str("general.name", "a name")
                        .Array("test.list", gg::Type::kI32, 2, i32s)
                        .Array("test.big", gg::Type::kU64, 2, u64s)
                        .Array("test.bools", gg::Type::kBool, 2, {std::byte{1}, std::byte{0}})
                        .Strings("tokenizer.ggml.tokens", {"a", "b"})
                        .U32("key with space", 1)
                        .Tensor("token_embd.weight", kQ8_0, {64, 2})
                        .Tensor("norm.weight", kF32, {8})
                        .Tensor("k.weight", kQ4_K, {256, 1})
                        .Tensor("fp4.weight", kNvfp4, {64, 2})
                        .Tensor("bf.weight", kBF16, {4, 4, 2})
                        .Tensor("blk.0.ffn_gate_exps.weight", kQ8_0, {32, 4, 3})
                        .Tensor("blk.0.ffn_down_exps.bias", kF16, {4, 3})
                        .Build();
  const auto c = ParseGguf(file);
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  EXPECT_EQ(c->container, "gguf");
  EXPECT_EQ(c->architecture, "test");
  ASSERT_EQ(c->tensors.size(), 7U);
  ASSERT_EQ(c->files.size(), 1U);
  EXPECT_EQ(c->files[0].bytes, file.size());

  const Tensor& q8 = c->tensors[0];
  EXPECT_EQ(q8.name, "token_embd.weight");
  EXPECT_EQ(q8.format.encoding, Encoding::kQ8_0);
  EXPECT_EQ(q8.format.layout, Layout::kGgmlBlocks);
  EXPECT_EQ(q8.format.shape, (format::Shape{.ne = {64, 2, 1, 1}, .rank = 2}));
  EXPECT_EQ(q8.part, PartRole::kData);
  EXPECT_EQ(q8.dtype, "q8_0");
  EXPECT_EQ(q8.dims, (std::vector<std::uint64_t>{64, 2}));
  EXPECT_EQ(q8.extent.bytes, 136U);
  EXPECT_EQ(q8.extent.offset % 32, 0U);
  EXPECT_EQ(c->tensors[1].format.layout, Layout::kDense);
  EXPECT_EQ(c->tensors[1].extent.offset, q8.extent.offset + 160);  // 136 padded to 32
  EXPECT_EQ(c->tensors[2].format.encoding, Encoding::kQ4_K);
  EXPECT_EQ(c->tensors[3].format.layout, Layout::kGgmlNvfp4Blocks);
  EXPECT_EQ(c->tensors[3].extent.bytes, 72U);
  EXPECT_EQ(c->tensors[4].format.shape.rank, 3U);
  EXPECT_FALSE(c->tensors[4].experts);
  EXPECT_TRUE(c->tensors[5].experts);
  EXPECT_FALSE(c->tensors[6].experts);  // two dimensions
  // The bytes are where the extents say.
  for (const Tensor& t : c->tensors) {
    const auto i = static_cast<std::size_t>(&t - c->tensors.data());
    EXPECT_EQ(file[t.extent.offset], static_cast<std::byte>((i * 31) & 0xFFU)) << t.name;
  }

  // Metadata, sorted, typed.
  EXPECT_TRUE(std::ranges::is_sorted(c->metadata, {}, &MetaEntry::key));
  EXPECT_EQ(*Get<std::int64_t>(*c, "test.block_count"), 2);
  EXPECT_EQ(*Get<double>(*c, "test.eps"), static_cast<double>(1e-6F));
  EXPECT_EQ(*Get<bool>(*c, "test.flag"), true);
  EXPECT_EQ(*Get<std::string>(*c, "general.name"), "a name");
  EXPECT_EQ(*Get<std::vector<std::int64_t>>(*c, "test.list"), (std::vector<std::int64_t>{3, -4}));
  EXPECT_TRUE(std::holds_alternative<std::monostate>(*c->FindValue("test.big")));
  EXPECT_EQ(*Get<std::vector<std::int64_t>>(*c, "test.bools"), (std::vector<std::int64_t>{1, 0}));
  EXPECT_EQ(*Get<std::vector<std::string>>(*c, "tokenizer.ggml.tokens"),
            (std::vector<std::string>{"a", "b"}));

  // What a mapping reads: no string lists, no none, no key it cannot name.
  std::map<std::string, spec::ParamValue> values;
  for (spec::SourceValue& v : ValuesOf(*c)) {
    values.emplace(v.key, std::move(v.value));
  }
  EXPECT_EQ(values.count("test.block_count"), 1U);
  EXPECT_EQ(values.count("test.list"), 1U);
  EXPECT_EQ(values.count("general.name"), 1U);
  EXPECT_EQ(values.count("test.big"), 0U);
  EXPECT_EQ(values.count("tokenizer.ggml.tokens"), 0U);
  EXPECT_EQ(values.count("key with space"), 0U);
  const spec::Source source = SourceOf(*c);
  EXPECT_EQ(source.architecture, "test");
  EXPECT_EQ(source.container, "gguf");
  ASSERT_EQ(source.tensors.size(), 7U);
  EXPECT_EQ(source.tensors[5].format, c->tensors[5].format);
  EXPECT_TRUE(source.tensors[5].experts);
}

TEST(ImportGgufTest, AlignmentAndPacking) {
  // An alignment of 64, and a file that stops at its last tensor's end.
  auto aligned = Gguf().U32("general.alignment", 64).Alignment(64);
  aligned.Tensor("a", kF32, {3}).Tensor("b", kF32, {5});
  const auto c = ParseGguf(aligned.Build(false));
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  EXPECT_EQ(c->tensors[1].extent.offset - c->tensors[0].extent.offset, 64U);
  EXPECT_EQ(c->tensors[0].extent.offset % 64, 0U);
  for (const std::uint32_t a : {0U, 3U, 48U}) {
    EXPECT_EQ(RuleOf(ParseGguf(Gguf().U32("general.alignment", a).Build())), Rule::kContainer) << a;
  }
  EXPECT_EQ(RuleOf(ParseGguf(Gguf().U64("general.alignment", std::uint64_t{1} << 32U).Build())),
            Rule::kContainer);
  EXPECT_EQ(RuleOf(ParseGguf(Gguf().Str("general.alignment", "32").Build())), Rule::kContainer);
  // Any integer type names the alignment.
  EXPECT_TRUE(ParseGguf(Gguf().U64("general.alignment", 32).Build()).has_value());
  // Offsets: packed as gguf.cpp writes them; a gap, a misaligned start, a
  // first not at 0 and another order are as unambiguous; an overlap is
  // refused.
  const auto offsets = [](std::uint64_t a, std::uint64_t b) {
    return ParseGguf(Gguf().Tensor("a", kF32, {3}, a).Tensor("b", kF32, {3}, b).Build(true, 64));
  };
  EXPECT_TRUE(offsets(0, 32).has_value());
  for (const auto& [a, b] :
       {std::pair<std::uint64_t, std::uint64_t>{0, 64}, {0, 12}, {32, 64}, {64, 0}}) {
    const auto placed = offsets(a, b);
    ASSERT_TRUE(placed.has_value()) << a << " " << b << ": " << placed.error().ToString();
    EXPECT_EQ(placed->tensors[1].extent.offset - placed->tensors[0].extent.offset, b - a);
  }
  EXPECT_EQ(RuleOf(offsets(0, 0)), Rule::kContainer);
  EXPECT_EQ(RuleOf(offsets(0, 8)), Rule::kContainer);
  EXPECT_EQ(RuleOf(offsets(8, 0)), Rule::kContainer);
  // Data past the end; bytes after the data section, which are ignored.
  const auto two = Gguf().Tensor("a", kF32, {3}).Tensor("b", kF32, {3});
  auto short_file = two.Build(false);
  short_file.pop_back();
  EXPECT_EQ(RuleOf(ParseGguf(short_file)), Rule::kContainer);
  EXPECT_TRUE(ParseGguf(two.Build(true)).has_value());
  EXPECT_TRUE(ParseGguf(two.Build(true, 1)).has_value());
  EXPECT_TRUE(ParseGguf(Gguf().Build()).has_value());  // no tensors
  EXPECT_TRUE(ParseGguf(Gguf().Build(true, 33)).has_value());
}

TEST(ImportGgufTest, EveryPrefixIsRefused) {
  std::vector<std::byte> f32s = Le(std::bit_cast<std::uint32_t>(1.0F), 4);
  const auto file = Gguf()
                        .U32("general.alignment", 32)
                        .Array("test.f", gg::Type::kF32, 1, f32s)
                        .Strings("test.s", {"one", "two"})
                        .Tensor("a", kQ8_0, {32, 2})
                        .Tensor("b", kF32, {3})
                        .Build(false);
  ASSERT_TRUE(ParseGguf(file).has_value());
  for (std::size_t n = 0; n < file.size(); ++n) {
    const auto rule = RuleOf(ParseGguf(View(file).first(n)));
    EXPECT_EQ(rule, Rule::kContainer) << n;
  }
}

TEST(ImportGgufTest, RefusesTypesShapesAndNames) {
  for (const std::uint32_t type : {4U, 5U, 31U, 36U, 38U, 43U, 1000U}) {
    EXPECT_EQ(RuleOf(ParseGguf(Gguf().Tensor("t", type, {32}).Build())), Rule::kUnsupported)
        << type;
  }
  EXPECT_EQ(RuleOf(ParseGguf(Gguf().Tensor("t", kQ4_K, {128}).Build())), Rule::kContainer);
  EXPECT_EQ(RuleOf(ParseGguf(Gguf().Tensor("t", kQ8_0, {33}).Build())), Rule::kContainer);
  const auto empty = ParseGguf(Gguf().Tensor("t", kF32, {4, 0}).Tensor("u", kF32, {1}).Build());
  ASSERT_TRUE(empty);
  ASSERT_EQ(empty->skipped_tensors.size(), 1U);
  EXPECT_EQ(empty->skipped_tensors[0].name, "t");
  ASSERT_EQ(empty->tensors.size(), 1U);
  EXPECT_EQ(empty->tensors[0].name, "u");
  // 2^62 F32 elements: 2^64 bytes.
  EXPECT_EQ(
      RuleOf(ParseGguf(
          Gguf().Tensor("t", kF32, {std::uint64_t{1} << 40U, std::uint64_t{1} << 22U}).Build())),
      Rule::kBounds);
  // Past the end of the file (2^40 bytes).
  EXPECT_EQ(RuleOf(ParseGguf(Gguf().Tensor("t", kF32, {std::uint64_t{1} << 38U}).Build())),
            Rule::kContainer);
  EXPECT_EQ(RuleOf(ParseGguf(Gguf().Tensor("t", kF32, {1}).Tensor("t", kF32, {1}).Build())),
            Rule::kContainer);
  EXPECT_EQ(RuleOf(ParseGguf(Gguf().U32("\xFF", 1).Build())), Rule::kContainer);
  EXPECT_EQ(RuleOf(ParseGguf(Gguf().Array("k", gg::Type::kArray, 0, {}).Build())),
            Rule::kContainer);
  EXPECT_EQ(RuleOf(ParseGguf(Gguf().Counts(std::uint64_t{1} << 17U, 0).Build())), Rule::kBounds);
  EXPECT_EQ(RuleOf(ParseGguf(Gguf().Counts(1, std::uint64_t{1} << 21U).Build())), Rule::kBounds);
  // The architecture: absent, not a string, too long.
  EXPECT_EQ(RuleOf(ParseGguf(Gguf().Remove("general.architecture").Build())), Rule::kContainer);
  EXPECT_EQ(RuleOf(ParseGguf(
                Gguf().Remove("general.architecture").U32("general.architecture", 1).Build())),
            Rule::kContainer);
  EXPECT_EQ(RuleOf(ParseGguf(Gguf()
                                 .Remove("general.architecture")
                                 .Str("general.architecture", std::string(201, 'a'))
                                 .Build())),
            Rule::kContainer);
  for (const std::string_view arch : {"a\nb", "\xFF", "x\x7F"}) {
    EXPECT_EQ(RuleOf(ParseGguf(
                  Gguf().Remove("general.architecture").Str("general.architecture", arch).Build())),
              Rule::kContainer);
  }
  EXPECT_EQ(RuleOf(ParseGguf(Gguf().Tensor("a\tb", kF32, {1}).Build())), Rule::kContainer);
  // Names past gguf.cpp's 63 bytes, up to the reader's cap.
  EXPECT_TRUE(
      ParseGguf(Gguf().Tensor(std::string(kMaxNameBytes, 'n'), kF32, {1}).Build()).has_value());
  EXPECT_EQ(
      RuleOf(ParseGguf(Gguf().Tensor(std::string(kMaxNameBytes + 1, 'n'), kF32, {1}).Build())),
      Rule::kContainer);
  // Strings and arrays past the reader's caps.
  EXPECT_EQ(RuleOf(ParseGguf(Gguf().Str("k", std::string((16U << 20U) + 1, 'x')).Build())),
            Rule::kBounds);
}

TEST(ImportGgufTest, RandomCorruptionsNeverCrash) {
  std::vector<std::byte> u32s = Le(1, 4);
  Append(u32s, 2, 4);
  const auto file = Gguf()
                        .U32("general.alignment", 32)
                        .Strings("tokens", {"x", "yy"})
                        .Array("ids", gg::Type::kU32, 2, u32s)
                        .U16("split.count", 1)
                        .Tensor("a", kQ8_0, {32, 2})
                        .Tensor("blk.0.ffn_up_exps.weight", kF32, {2, 2, 2})
                        .Tensor("b", kNvfp4, {64})
                        .Build();
  Corrupt(file, [](std::span<const std::byte> b) { return ParseGguf(b); });
}

TEST(ImportGgufTest, SplitKeysInOneFile) {
  const auto split = [](std::uint16_t no, std::uint16_t count, std::int32_t tensors) {
    return Gguf()
        .U16("split.no", no)
        .U16("split.count", count)
        .I32("split.tensors.count", tensors)
        .Tensor("a", kF32, {2})
        .Build();
  };
  EXPECT_TRUE(ParseGguf(split(0, 1, 1)).has_value());
  EXPECT_EQ(RuleOf(ParseGguf(split(0, 2, 1))), Rule::kShards);
  EXPECT_EQ(RuleOf(ParseGguf(split(0, 1, 2))), Rule::kShards);
  EXPECT_EQ(RuleOf(ParseGguf(split(1, 1, 1))), Rule::kShards);
  EXPECT_EQ(RuleOf(ParseGguf(split(0, 0, 1))), Rule::kShards);
  EXPECT_EQ(RuleOf(ParseGguf(split(0, 1, -1))), Rule::kShards);
  // Any integer type is a count; a string is not.
  EXPECT_TRUE(ParseGguf(Gguf().U32("split.count", 1).Build()).has_value());
  EXPECT_EQ(RuleOf(ParseGguf(Gguf().Str("split.count", "1").Build())), Rule::kShards);
  // llama.cpp loads a split set without split.tensors.count.
  EXPECT_TRUE(
      ParseGguf(Gguf().U16("split.no", 0).U16("split.count", 1).Tensor("a", kF32, {2}).Build())
          .has_value());
}

// The Gemma 2 mapping applied to a small checkpoint of its tensors and keys.
TEST(ImportGgufTest, MakesTheSourceAMappingReads) {
  Gguf g;
  g.Remove("general.architecture")
      .Str("general.architecture", "gemma2")
      .U32("gemma2.block_count", 2)
      .U32("gemma2.context_length", 128)
      .U32("gemma2.embedding_length", 8)
      .U32("gemma2.feed_forward_length", 16)
      .U32("gemma2.attention.head_count", 2)
      .U32("gemma2.attention.head_count_kv", 1)
      .U32("gemma2.attention.key_length", 4)
      .U32("gemma2.attention.value_length", 4)
      .F32("gemma2.attention.layer_norm_rms_epsilon", 1e-6F)
      .F32("gemma2.attn_logit_softcapping", 50.0F)
      .F32("gemma2.final_logit_softcapping", 30.0F)
      .U32("gemma2.attention.sliding_window", 64)
      .Strings("tokenizer.ggml.tokens", {"a", "b"});
  g.Tensor("token_embd.weight", kF32, {8, 10}).Tensor("output_norm.weight", kF32, {8});
  for (int il = 0; il < 2; ++il) {
    const auto name = [&](std::string_view t) { return std::format("blk.{}.{}.weight", il, t); };
    g.Tensor(name("attn_norm"), kF32, {8})
        .Tensor(name("attn_q"), kF32, {8, 8})
        .Tensor(name("attn_k"), kF32, {8, 4})
        .Tensor(name("attn_v"), kF32, {8, 4})
        .Tensor(name("attn_output"), kF32, {8, 8})
        .Tensor(name("post_attention_norm"), kF32, {8})
        .Tensor(name("ffn_norm"), kF32, {8})
        .Tensor(name("ffn_gate"), kF32, {8, 16})
        .Tensor(name("ffn_up"), kF32, {8, 16})
        .Tensor(name("ffn_down"), kF32, {16, 8})
        .Tensor(name("post_ffw_norm"), kF32, {8});
  }
  const auto c = ParseGguf(g.Build());
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  const spec::Mapping* mapping = spec::FindMapping(c->architecture);
  ASSERT_NE(mapping, nullptr);
  const auto s = spec::Synthesize(*mapping, SourceOf(*c), ValuesOf(*c));
  ASSERT_TRUE(s.has_value()) << s.error();
  ASSERT_EQ(s->stages.size(), 1U);
  EXPECT_EQ(s->stages[0].layers.size(), 2U);
  EXPECT_EQ(s->stages[0].context, 128U);
  EXPECT_EQ(s->stages[0].folds, std::vector<std::string>{"norm.plus_one"});
  ASSERT_TRUE(s->stages[0].heads.output.has_value());
  if (const auto& output = s->stages[0].heads.output) {
    EXPECT_EQ(output->weights.at(0).tensor, "token_embd.weight");
  }
}

// ---------------------------------------------------------------- files

using ImportGgufFilesTest = ScratchTest;

// Three split files as gguf-split writes them: the first with the
// metadata, each with its split keys.
std::vector<std::vector<std::byte>> Splits(std::uint16_t count = 3) {
  std::vector<std::vector<std::byte>> out;
  for (std::uint16_t i = 0; i < count; ++i) {
    Gguf g;
    if (i != 0) {
      g.Remove("general.architecture");
    }
    g.U16("split.no", i).U16("split.count", count).I32("split.tensors.count", 2 * count);
    if (i == 0) {
      g.U32("test.block_count", 1);
    }
    g.Tensor(std::format("t{}a", i), kF32, {3}).Tensor(std::format("t{}b", i), kQ8_0, {32});
    out.push_back(g.Build(false));
  }
  return out;
}

std::string SplitFile(int no, int count) {
  return std::format("model-{:05}-of-{:05}.gguf", no, count);
}

TEST_F(ImportGgufFilesTest, ReadsSplitFilesAndTheirBytes) {
  const auto splits = Splits();
  for (int i = 0; i < 3; ++i) {
    Write(dir_ / SplitFile(i + 1, 3), splits[static_cast<std::size_t>(i)]);
  }
  const auto c = ReadCheckpoint(dir_ / SplitFile(1, 3));
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  ASSERT_EQ(c->files.size(), 3U);
  EXPECT_EQ(c->files[2].name, SplitFile(3, 3));
  EXPECT_EQ(c->files[2].path, dir_ / SplitFile(3, 3));
  ASSERT_EQ(c->tensors.size(), 6U);
  EXPECT_EQ(c->tensors[4].name, "t2a");
  EXPECT_EQ(c->tensors[4].extent.file, 2U);
  EXPECT_EQ(*Get<std::int64_t>(*c, "split.no"), 0);
  EXPECT_EQ(*Get<std::int64_t>(*c, "test.block_count"), 1);
  // The tensors' bytes, each read from its file opened again.
  for (const Tensor& t : c->tensors) {
    std::vector<std::byte> bytes(t.extent.bytes);
    ASSERT_TRUE(c->Read(t.extent, 0, bytes).has_value()) << t.name;
    const auto& file = splits[t.extent.file];
    EXPECT_TRUE(std::equal(bytes.begin(), bytes.end(),
                           file.begin() + static_cast<std::ptrdiff_t>(t.extent.offset)))
        << t.name;
  }
  std::vector<std::byte> past(c->tensors[0].extent.bytes + 1);
  EXPECT_EQ(Failed(c->Read(c->tensors[0].extent, 0, past), &Error::rule), Rule::kBounds);
  std::vector<std::byte> one(1);
  EXPECT_EQ(Failed(c->Read(c->tensors[0].extent, c->tensors[0].extent.bytes, one), &Error::rule),
            Rule::kBounds);
}

TEST_F(ImportGgufFilesTest, RefusesSplitSetsThatDisagree) {
  const auto write = [&](const std::vector<std::vector<std::byte>>& files) {
    std::filesystem::remove_all(dir_);
    std::filesystem::create_directories(dir_);
    for (std::size_t i = 0; i < files.size(); ++i) {
      Write(dir_ / SplitFile(static_cast<int>(i) + 1, 3), files[i]);
    }
    return ReadGguf(dir_ / SplitFile(1, 3));
  };
  auto files = Splits();
  // A missing split.
  EXPECT_EQ(RuleOf(write({files[0], files[1]})), Rule::kFileType);
  // A split's number or count not its place's.
  auto swapped = files;
  std::swap(swapped[1], swapped[2]);
  EXPECT_EQ(RuleOf(write(swapped)), Rule::kShards);
  auto other_count = files;
  other_count[2] = Splits(4)[2];
  EXPECT_EQ(RuleOf(write(other_count)), Rule::kShards);
  // A key the first file has, with another value.
  auto disagree = files;
  disagree[1] = Gguf()
                    .Remove("general.architecture")
                    .U16("split.no", 1)
                    .U16("split.count", 3)
                    .I32("split.tensors.count", 6)
                    .Str("general.architecture", "other")
                    .Tensor("t1a", kF32, {3})
                    .Tensor("t1b", kQ8_0, {32})
                    .Build(false);
  EXPECT_EQ(RuleOf(write(disagree)), Rule::kShards);
  // A tensor in two files.
  auto twice = files;
  twice[2] = Gguf()
                 .Remove("general.architecture")
                 .U16("split.no", 2)
                 .U16("split.count", 3)
                 .I32("split.tensors.count", 6)
                 .Tensor("t0a", kF32, {3})
                 .Tensor("t2b", kQ8_0, {32})
                 .Build(false);
  EXPECT_EQ(RuleOf(write(twice)), Rule::kShards);
  // A tensor count other than split.tensors.count.
  auto fewer = files;
  fewer[2] = Gguf()
                 .Remove("general.architecture")
                 .U16("split.no", 2)
                 .U16("split.count", 3)
                 .I32("split.tensors.count", 6)
                 .Tensor("t2a", kF32, {3})
                 .Build(false);
  EXPECT_EQ(RuleOf(write(fewer)), Rule::kShards);
  // Read from a later split, or a first file not named as splits are.
  ASSERT_TRUE(write(files).has_value());
  EXPECT_EQ(RuleOf(ReadGguf(dir_ / SplitFile(2, 3))), Rule::kShards);
  Write(dir_ / "renamed.gguf", files[0]);
  EXPECT_EQ(RuleOf(ReadGguf(dir_ / "renamed.gguf")), Rule::kShards);
}

TEST_F(ImportGgufFilesTest, SkippedNamesStayValidAcrossSplitAssembly) {
  const auto write = [&](std::string_view last) {
    for (int i = 0; i < 2; ++i) {
      Write(dir_ / SplitFile(i + 1, 2), Gguf()
                                            .U16("split.no", static_cast<std::uint16_t>(i))
                                            .U16("split.count", 2)
                                            .I32("split.tensors.count", 4)
                                            .Tensor(i == 0 ? "a" : "c", kF32, {1})
                                            .Tensor(i == 0 ? "b" : std::string(last), kF32, {0})
                                            .Build());
    }
    return ReadGguf(dir_ / SplitFile(1, 2));
  };
  auto unique = write("d");
  ASSERT_TRUE(unique) << unique.error().ToString();
  EXPECT_EQ(unique->tensors.size(), 2U);
  ASSERT_EQ(unique->skipped_tensors.size(), 2U);
  EXPECT_EQ(unique->skipped_tensors[0].name, "b");
  EXPECT_EQ(unique->skipped_tensors[1].name, "d");
  EXPECT_EQ(RuleOf(write("a")), Rule::kShards);  // live name in the earlier split
  EXPECT_EQ(RuleOf(write("b")), Rule::kShards);  // skipped name in the earlier split
}

// Files are opened as any file is, links followed (D-073 as amended on
// 2026-10-09): who could change them is not the reader's business, but
// only a regular file is opened.
TEST_F(ImportGgufFilesTest, OpensRegularFiles) {
  const auto file = Gguf().Tensor("a", kF32, {2}).Build();
  Write(dir_ / "m.gguf", file);
  ASSERT_TRUE(ReadGguf(dir_ / "m.gguf").has_value());
  // Through a link, as a Hugging Face cache's snapshots link into blobs.
  std::filesystem::create_directories(dir_ / "blobs");
  Write(dir_ / "blobs" / "abc", file);
  std::filesystem::create_symlink("blobs/abc", dir_ / "linked.gguf");
  EXPECT_TRUE(ReadCheckpoint(dir_ / "linked.gguf").has_value());
  // A file others can write, in a directory others can change.
  ::chmod((dir_ / "m.gguf").c_str(), 0666);
  EXPECT_TRUE(ReadGguf(dir_ / "m.gguf").has_value());
  std::filesystem::create_directories(dir_ / "open");
  Write(dir_ / "open" / "m.gguf", file);
  ::chmod((dir_ / "open").c_str(), 0777);
  EXPECT_TRUE(ReadGguf(dir_ / "open" / "m.gguf").has_value());
  ::chmod((dir_ / "open").c_str(), 0755);
  // Not a regular file; absent.
  std::filesystem::create_directories(dir_ / "dir.gguf");
  EXPECT_EQ(RuleOf(ReadGguf(dir_ / "dir.gguf")), Rule::kFileType);
  ASSERT_EQ(::mkfifo((dir_ / "fifo.gguf").c_str(), 0600), 0);
  EXPECT_EQ(RuleOf(ReadGguf(dir_ / "fifo.gguf")), Rule::kFileType);
  EXPECT_EQ(RuleOf(ReadGguf(dir_ / "absent.gguf")), Rule::kFileType);
  std::filesystem::create_symlink("fifo.gguf", dir_ / "to-fifo.gguf");
  EXPECT_EQ(RuleOf(ReadGguf(dir_ / "to-fifo.gguf")), Rule::kFileType);
  // Links that loop, and a link to nothing.
  std::filesystem::create_symlink("loop-b.gguf", dir_ / "loop-a.gguf");
  std::filesystem::create_symlink("loop-a.gguf", dir_ / "loop-b.gguf");
  EXPECT_EQ(RuleOf(ReadGguf(dir_ / "loop-a.gguf")), Rule::kFileType);
  std::filesystem::create_symlink("blobs/missing", dir_ / "dangling.gguf");
  const auto dangling = ReadGguf(dir_ / "dangling.gguf");
  EXPECT_EQ(RuleOf(dangling), Rule::kFileType);
  if (!dangling) {
    EXPECT_EQ(dangling.error().reason, "a checkpoint file is a link to nothing");
  }
  // A path no reader claims.
  Write(dir_ / "m.bin", file);
  EXPECT_EQ(RuleOf(ReadCheckpoint(dir_ / "m.bin")), Rule::kFileType);
}

TEST_F(ImportGgufFilesTest, ReadsConfiguredGgufComponentAndRetainsConfigReceipt) {
  Write(dir_ / "config.json", R"({"_class_name":"QwenImage21Transformer2DModel","num_layers":1})");
  Write(dir_ / "weights.gguf", Gguf()
                                   .Remove("general.architecture")
                                   .Str("general.architecture", "QwenImage21Transformer2DModel")
                                   .Str("qwen_image.general.architecture", "qwen_image")
                                   .U32("qwen_image.block_count", 1)
                                   .Tensor("weight", kBF16, {4, 4})
                                   .Build());
  auto checkpoint = ReadCheckpoint(dir_);
  ASSERT_TRUE(checkpoint) << checkpoint.error().ToString();
  EXPECT_EQ(checkpoint->container, "gguf");
  EXPECT_EQ(checkpoint->architecture, "QwenImage21Transformer2DModel");
  EXPECT_EQ(*Get<std::int64_t>(*checkpoint, "num_layers"), 1);
  EXPECT_EQ(*Get<std::int64_t>(*checkpoint, "qwen_image.block_count"), 1);
  ASSERT_EQ(checkpoint->files.size(), 2U);
  EXPECT_EQ(checkpoint->files.back().name, "config.json");
  EXPECT_EQ(checkpoint->files.back().parsed.bytes, checkpoint->files.back().bytes);
  EXPECT_EQ(checkpoint->tensors.size(), 1U);
  EXPECT_EQ(checkpoint->tensors.front().extent.file, 0U);

  Write(dir_ / "model.safetensors", "competing");
  EXPECT_EQ(RuleOf(ReadCheckpoint(dir_)), Rule::kShards);
}

TEST_F(ImportGgufFilesTest, ConfiguredComponentUsesConfigArchitectureWithoutInventingGgufMetadata) {
  Write(dir_ / "config.json", R"({"_class_name":"QwenImage21Transformer2DModel","num_layers":1})");
  Write(dir_ / "weights.gguf", Gguf()
                                   .Remove("general.architecture")
                                   .U32("qwen_image.block_count", 1)
                                   .Tensor("weight", kBF16, {4, 4})
                                   .Build());

  const auto configured = ReadCheckpoint(dir_);
  ASSERT_TRUE(configured) << configured.error().ToString();
  EXPECT_EQ(configured->architecture, "QwenImage21Transformer2DModel");
  EXPECT_EQ(configured->FindValue("general.architecture"), nullptr);
  EXPECT_EQ(*Get<std::int64_t>(*configured, "qwen_image.block_count"), 1);
  EXPECT_EQ(RuleOf(ReadGguf(dir_ / "weights.gguf")), Rule::kContainer);
}

TEST_F(ImportGgufFilesTest, ConfiguredDirectoryConsumesItsCompleteTwoFileSplitSet) {
  Write(dir_ / "config.json", R"({"_class_name":"test"})");
  const auto split = Splits(2);
  for (std::size_t i = 0; i < split.size(); ++i)
    Write(dir_ / SplitFile(static_cast<int>(i) + 1, 2), split[i]);

  const auto checkpoint = ReadCheckpoint(dir_);
  ASSERT_TRUE(checkpoint) << checkpoint.error().ToString();
  ASSERT_EQ(checkpoint->files.size(), 3U);
  EXPECT_EQ(checkpoint->files[0].name, SplitFile(1, 2));
  EXPECT_EQ(checkpoint->files[1].name, SplitFile(2, 2));
  EXPECT_EQ(checkpoint->files[2].name, "config.json");
  EXPECT_EQ(checkpoint->tensors.size(), 4U);
}

TEST_F(ImportGgufFilesTest, ConfiguredDirectoryRejectsConflictingArchitectureAndMetadata) {
  Write(dir_ / "config.json", R"({"_class_name":"QwenImage21Transformer2DModel","num_layers":1})");
  Write(dir_ / "weights.gguf",
        Gguf().U32("qwen_image.block_count", 1).Tensor("weight", kBF16, {4, 4}).Build());
  EXPECT_EQ(RuleOf(ReadCheckpoint(dir_)), Rule::kConfig);

  Write(dir_ / "weights.gguf", Gguf()
                                   .Remove("general.architecture")
                                   .U32("num_layers", 2)
                                   .Tensor("weight", kBF16, {4, 4})
                                   .Build());
  EXPECT_EQ(RuleOf(ReadCheckpoint(dir_)), Rule::kConfig);

  Write(dir_ / "config.json", "{\"_class_name\":\"bad\\nname\"}");
  EXPECT_EQ(RuleOf(ReadCheckpoint(dir_)), Rule::kConfig);
}

TEST_F(ImportGgufFilesTest, ConfiguredDirectoryRejectsHeadersThatDropOrDisagreeWithSelectedFiles) {
  Write(dir_ / "config.json", R"({"_class_name":"QwenImage21Transformer2DModel"})");
  const auto first = dir_ / SplitFile(1, 2);
  const auto second = dir_ / SplitFile(2, 2);

  // Split-looking filenames cannot turn two independent single files into
  // one valid set; the second file must not be silently ignored.
  Write(first, Gguf().Tensor("one", kF32, {4}).Build());
  Write(second, Gguf().Tensor("two", kF32, {4}).Build());
  EXPECT_EQ(RuleOf(ReadCheckpoint(dir_)), Rule::kShards);

  std::filesystem::remove(first);
  std::filesystem::remove(second);
  // The first header describes one file while the directory selection names
  // two; the selected filename inventory is still authoritative.
  Write(first, Gguf()
                   .U16("split.no", 0)
                   .U16("split.count", 1)
                   .I32("split.tensors.count", 1)
                   .Tensor("one", kF32, {4})
                   .Build());
  Write(second, Gguf().Tensor("two", kF32, {4}).Build());
  EXPECT_EQ(RuleOf(ReadCheckpoint(dir_)), Rule::kShards);
}

TEST_F(ImportGgufFilesTest, ConfiguredDirectoryRejectsCompetingSetsAndBoundsCandidateCount) {
  Write(dir_ / "config.json", R"({"_class_name":"QwenImage21Transformer2DModel"})");
  for (const std::string_view name : {"one-00001-of-00002.gguf", "one-00002-of-00002.gguf",
                                      "two-00001-of-00002.gguf", "two-00002-of-00002.gguf"})
    Write(dir_ / name, "");
  EXPECT_EQ(RuleOf(ReadCheckpoint(dir_)), Rule::kShards);

  std::filesystem::remove_all(dir_);
  std::filesystem::create_directories(dir_);
  Write(dir_ / "config.json", R"({"_class_name":"QwenImage21Transformer2DModel"})");
  for (std::uint32_t i = 0; i <= kMaxGgufSplits; ++i)
    Write(dir_ / std::format("candidate-{:04}.gguf", i), "");
  EXPECT_EQ(RuleOf(ReadCheckpoint(dir_)), Rule::kBounds);
}

TEST_F(ImportGgufFilesTest, OptionalFileDistinguishesAbsenceFromBrokenCheckpoint) {
  namespace fs = std::filesystem;
  const auto path = dir_ / "optional.json";
  auto absent = OpenCheckpointFileIfPresent(path, 7);
  ASSERT_TRUE(absent.has_value());
  EXPECT_FALSE(absent->has_value());
  Write(path, "abc");
  auto regular = OpenCheckpointFileIfPresent(path, 7);
  ASSERT_TRUE(regular.has_value());
  ASSERT_TRUE(regular->has_value());
  EXPECT_EQ((**regular).bytes, 3U);
  EXPECT_EQ(ReadDocument(**regular, 3, 7), "abc");
  EXPECT_EQ(Failed(ReadDocument(**regular, 2, 7), &Error::rule), Rule::kBounds);
  fs::remove(path);
  // An already-open checkpoint keeps its pinned file; a later open sees absence.
  EXPECT_EQ(ReadDocument(**regular, 3, 7), "abc");
  absent = OpenCheckpointFileIfPresent(path, 7);
  ASSERT_TRUE(absent.has_value());
  EXPECT_FALSE(absent->has_value());
  fs::create_symlink("missing-blob", path);
  auto dangling = OpenCheckpointFileIfPresent(path, 7);
  ASSERT_FALSE(dangling.has_value());
  EXPECT_EQ(dangling.error().rule, Rule::kFileType);
  EXPECT_EQ(dangling.error().file, 7U);
  fs::remove(path);
  ASSERT_EQ(::mkfifo(path.c_str(), 0600), 0);
  auto fifo = OpenCheckpointFileIfPresent(path, 7);
  ASSERT_FALSE(fifo.has_value());
  EXPECT_EQ(fifo.error().rule, Rule::kFileType);
  EXPECT_EQ(fifo.error().file, 7U);
}

// A tensor's bytes come from the file its reader read: one renamed over
// it or shrunk under it fails the read.
TEST_F(ImportGgufFilesTest, ReadsOnlyTheFilesItRead) {
  const auto file = Gguf().Tensor("a", kF32, {64}).Build();
  Write(dir_ / "m.gguf", file);
  const auto c = ReadGguf(dir_ / "m.gguf");
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  const Extent extent = c->tensors[0].extent;
  std::vector<std::byte> bytes(extent.bytes);
  ASSERT_TRUE(c->Read(extent, 0, bytes).has_value());
  EXPECT_TRUE(std::equal(bytes.begin(), bytes.end(),
                         file.begin() + static_cast<std::ptrdiff_t>(extent.offset)));
  // Another file renamed over the one read.
  Write(dir_ / "new.gguf", file);
  std::filesystem::rename(dir_ / "new.gguf", dir_ / "m.gguf");
  EXPECT_EQ(Failed(c->Read(extent, 0, bytes), &Error::rule), Rule::kIo);
  // The file read shrunk under the checkpoint.
  const auto again = ReadGguf(dir_ / "m.gguf");
  ASSERT_TRUE(again.has_value()) << again.error().ToString();
  std::filesystem::resize_file(dir_ / "m.gguf", extent.offset + 8);
  EXPECT_EQ(Failed(again->Read(extent, 0, bytes), &Error::rule), Rule::kIo);
  // Gone.
  std::filesystem::remove(dir_ / "m.gguf");
  EXPECT_EQ(Failed(again->Read(extent, 0, bytes), &Error::rule), Rule::kFileType);
  // A checkpoint parsed from memory has no file to read.
  const auto memory = ParseGguf(file);
  ASSERT_TRUE(memory.has_value());
  EXPECT_EQ(Failed(memory->Read(extent, 0, bytes), &Error::rule), Rule::kIo);
  // A link to a device is refused before it is opened.
  std::filesystem::create_symlink("/dev/zero", dir_ / "zero.gguf");
  EXPECT_EQ(RuleOf(ReadGguf(dir_ / "zero.gguf")), Rule::kFileType);
}

// The kept-file rule (files.h): a file kept verbatim must resolve inside
// the checkpoint, or inside a Hugging Face cache repository's blobs/
// when the checkpoint is one of its snapshots; a link a repository
// planted to a file elsewhere does not.
TEST_F(ImportGgufFilesTest, KeptFilesResolveInsideTheCheckpoint) {
  namespace fs = std::filesystem;
  // A plain checkpoint directory.
  const fs::path repo = dir_ / "repo";
  Write(repo / "tokenizer.json", "{}");
  Write(repo / "sub" / "scheduler_config.json", "{}");
  fs::create_symlink("sub/scheduler_config.json", repo / "inner_link.json");
  Write(dir_ / "secret", "the user's own");
  fs::create_symlink(dir_ / "secret", repo / "planted.json");
  fs::create_symlink("../secret", repo / "relative.json");
  EXPECT_TRUE(ResolvesInside(repo, repo / "tokenizer.json"));
  EXPECT_TRUE(ResolvesInside(repo, repo / "sub" / "scheduler_config.json"));
  EXPECT_TRUE(ResolvesInside(repo, repo / "inner_link.json"));
  EXPECT_FALSE(ResolvesInside(repo, repo / "planted.json"));
  EXPECT_FALSE(ResolvesInside(repo, repo / "relative.json"));
  EXPECT_FALSE(ResolvesInside(repo, repo / "absent.json"));
  EXPECT_FALSE(ResolvesInside(repo, repo));  // the tree itself is not a file in it
  // A Hugging Face cache: snapshot files link into the repository's blobs.
  const fs::path cache = dir_ / "hub" / "models--org--name";
  const fs::path snapshot = cache / "snapshots" / "0123abcd";
  Write(cache / "blobs" / "f00d", "{}");
  fs::create_directories(snapshot / "scheduler");
  fs::create_symlink("../../blobs/f00d", snapshot / "tokenizer.json");
  fs::create_symlink("../../../blobs/f00d", snapshot / "scheduler" / "scheduler_config.json");
  fs::create_symlink(dir_ / "secret", snapshot / "planted.json");
  Write(cache / "refs" / "main", "0123abcd");
  fs::create_symlink("../../refs/main", snapshot / "outside_blobs.json");
  EXPECT_TRUE(ResolvesInside(snapshot, snapshot / "tokenizer.json"));
  EXPECT_TRUE(ResolvesInside(snapshot, snapshot / "scheduler" / "scheduler_config.json"));
  // A component's directory as the tree: still the snapshot's repository.
  EXPECT_TRUE(
      ResolvesInside(snapshot / "scheduler", snapshot / "scheduler" / "scheduler_config.json"));
  EXPECT_FALSE(ResolvesInside(snapshot, snapshot / "planted.json"));
  EXPECT_FALSE(ResolvesInside(snapshot, snapshot / "outside_blobs.json"));
  // A blobs/ that is itself a link elsewhere is not the repository's.
  const fs::path linked = dir_ / "hub" / "models--org--other";
  Write(dir_ / "elsewhere" / "f00d", "{}");
  fs::create_directories(linked / "snapshots" / "rev");
  fs::create_directory_symlink(dir_ / "elsewhere", linked / "blobs");
  fs::create_symlink("../../blobs/f00d", linked / "snapshots" / "rev" / "tokenizer.json");
  EXPECT_FALSE(ResolvesInside(linked / "snapshots" / "rev",
                              linked / "snapshots" / "rev" / "tokenizer.json"));
}

TEST_F(ImportGgufFilesTest, ReadsLargeHeadersInGrowingPrefixes) {
  // A header past the first read: a vocabulary of 300,000 tokens.
  std::vector<std::string> tokens;
  tokens.reserve(300000);
  for (int i = 0; i < 300000; ++i) {
    tokens.push_back(std::format("token{}", i));
  }
  const auto file = Gguf().Strings("tokenizer.ggml.tokens", tokens).Tensor("a", kF32, {2}).Build();
  ASSERT_GT(file.size(), kGgufFirstRead * 4);
  Write(dir_ / "big.gguf", file);
  const auto c = ReadGguf(dir_ / "big.gguf");
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  EXPECT_EQ(Get<std::vector<std::string>>(*c, "tokenizer.ggml.tokens")->size(), 300000U);
  // Truncated inside the header, after the first read.
  Write(dir_ / "cut.gguf", View(file).first(kGgufFirstRead + 100));
  EXPECT_EQ(RuleOf(ReadGguf(dir_ / "cut.gguf")), Rule::kContainer);
}

// ---------------------------------------------------------------- safetensors

constexpr std::string_view kConfig = R"({"model_type":"test","num_layers":2})";

TEST(ImportSafetensorsTest, ReadsTensorsAndConfig) {
  const std::string config = R"({
    "model_type": "test_arch",
    "architectures": ["TestForCausalLM"],
    "num_hidden_layers": 2,
    "rms_norm_eps": 1e-06,
    "rope_theta": 10000.0,
    "huge": 123456789012345678901234567890,
    "flag": true,
    "nothing": null,
    "ints": [1, -2, 3],
    "reals": [1, 2.5],
    "mixed": [1, "a"],
    "flags": [false, true, true],
    "flags_and_ints": [true, 1],
    "nested": [[1]],
    "empty": [],
    "text_config": {"hidden_size": 8, "rope": {"type": "yarn", "factor": 4.0}},
    "quantization_config": null
  })";
  const auto shard =
      Shard({E("b.weight", "BF16", {8, 4}), E("a.bias", "F32", {8}), E("ids", "I64", {3}),
             E("deep", "U8", {2, 3, 4, 5, 6}), E("scales", "F8_E8M0", {2}), E("scalar", "F32", {}),
             E("model.layers.0.mlp.experts.gate_up_proj", "BF16", {2, 3, 4})},
            R"({"format":"pt"})");
  const auto c = ParseSafetensors(shard, config);
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  EXPECT_EQ(c->container, "safetensors");
  EXPECT_EQ(c->architecture, "test_arch");
  EXPECT_TRUE(c->quantization.empty());
  ASSERT_EQ(c->tensors.size(), 7U);
  const Tensor& b = c->tensors[0];
  EXPECT_EQ(b.name, "b.weight");
  EXPECT_EQ(b.dtype, "BF16");
  EXPECT_EQ(b.dims, (std::vector<std::uint64_t>{8, 4}));
  EXPECT_EQ(b.format.encoding, Encoding::kBF16);
  EXPECT_EQ(b.format.layout, Layout::kDense);
  EXPECT_EQ(b.format.shape, (format::Shape{.ne = {4, 8, 1, 1}, .rank = 2}));  // GGML's order
  const std::uint64_t data = shard.size() - (64 + 32 + 24 + 720 + 2 + 4 + 48);
  EXPECT_EQ(b.extent.offset, data);
  EXPECT_EQ(b.extent.bytes, 64U);
  EXPECT_EQ(c->tensors[1].extent.offset, data + 64);
  EXPECT_EQ(c->tensors[3].format.shape, (format::Shape{.ne = {6, 5, 4, 6}, .rank = 4}));
  EXPECT_EQ(c->tensors[4].format.encoding, Encoding::kE8M0);
  EXPECT_EQ(c->tensors[5].format.shape.rank, 0U);
  EXPECT_TRUE(c->tensors[6].experts);
  EXPECT_FALSE(c->tensors[0].experts);

  EXPECT_EQ(*Get<std::int64_t>(*c, "num_hidden_layers"), 2);
  EXPECT_EQ(*Get<double>(*c, "rms_norm_eps"), 1e-6);
  EXPECT_EQ(*Get<double>(*c, "rope_theta"), 10000.0);
  EXPECT_EQ(*Get<double>(*c, "huge"), 123456789012345678901234567890.0);
  EXPECT_EQ(*Get<bool>(*c, "flag"), true);
  EXPECT_TRUE(std::holds_alternative<std::nullptr_t>(*c->FindValue("nothing")));
  EXPECT_EQ(*Get<std::vector<std::int64_t>>(*c, "ints"), (std::vector<std::int64_t>{1, -2, 3}));
  EXPECT_EQ(*Get<std::vector<double>>(*c, "reals"), (std::vector<double>{1.0, 2.5}));
  EXPECT_TRUE(std::holds_alternative<std::monostate>(*c->FindValue("mixed")));
  // A list of flags reads as integers 0 and 1 (as a GGUF bool array does);
  // flags beside numbers are a mixed list.
  EXPECT_EQ(*Get<std::vector<std::int64_t>>(*c, "flags"), (std::vector<std::int64_t>{0, 1, 1}));
  EXPECT_TRUE(std::holds_alternative<std::monostate>(*c->FindValue("flags_and_ints")));
  EXPECT_TRUE(std::holds_alternative<std::monostate>(*c->FindValue("nested")));
  EXPECT_EQ(*Get<std::vector<std::int64_t>>(*c, "empty"), std::vector<std::int64_t>{});
  EXPECT_EQ(*Get<std::vector<std::string>>(*c, "architectures"),
            std::vector<std::string>{"TestForCausalLM"});
  EXPECT_EQ(*Get<std::int64_t>(*c, "text_config.hidden_size"), 8);
  EXPECT_EQ(*Get<std::string>(*c, "text_config.rope.type"), "yarn");
  EXPECT_EQ(c->FindValue("quantization_config"), nullptr);
  EXPECT_TRUE(std::ranges::is_sorted(c->metadata, {}, &MetaEntry::key));
  // The data tiles in offset order whatever the header's order.
  const auto reordered =
      Shard({E("x", "F32", {2}), E("y", "F32", {1})}, {}, {{0, "[4,12]"}, {1, "[0,4]"}});
  const auto r = ParseSafetensors(reordered, kConfig);
  ASSERT_TRUE(r.has_value()) << r.error().ToString();
  EXPECT_EQ(r->tensors[0].name, "y");
  EXPECT_EQ(r->tensors[1].name, "x");
  // Padding spaces after the header are safetensors' own alignment.
  EXPECT_TRUE(ParseSafetensors(Shard({E("x", "F32", {2})}, {}, {}, "   "), kConfig).has_value());
}

TEST(ImportSafetensorsTest, EveryPrefixIsRefused) {
  const auto shard = Shard({E("a", "F32", {3}), E("b", "BF16", {2, 2})}, R"({"k":"v"})");
  ASSERT_TRUE(ParseSafetensors(shard, kConfig).has_value());
  for (std::size_t n = 0; n < shard.size(); ++n) {
    EXPECT_EQ(RuleOf(ParseSafetensors(View(shard).first(n), kConfig)), Rule::kContainer) << n;
  }
}

TEST(ImportSafetensorsTest, RandomCorruptionsNeverCrash) {
  const auto shard = Shard({E("a.weight", "U8", {4, 16}), E("a.weight_scale", "F8_E4M3", {4, 2}),
                            E("a.weight_scale_2", "F32", {}), E("b", "BF16", {2, 3, 4})},
                           R"({"format":"pt"})");
  const std::string config =
      R"({"model_type":"t","quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4","group_size":16}})";
  ASSERT_TRUE(ParseSafetensors(shard, config).has_value());
  Corrupt(shard, [&](std::span<const std::byte> b) { return ParseSafetensors(b, config); });
  const auto config_bytes = std::as_bytes(std::span(config.data(), config.size()));
  Corrupt(std::vector<std::byte>(config_bytes.begin(), config_bytes.end()),
          [&](std::span<const std::byte> b) {
            return ParseSafetensors(
                shard, std::string_view(reinterpret_cast<const char*>(b.data()), b.size()));
          });
}

TEST(ImportSafetensorsTest, RefusesHeaders) {
  const auto rule = [](const std::vector<std::byte>& shard) {
    return RuleOf(ParseSafetensors(shard, kConfig));
  };
  // The length: past the cap, past the file.
  EXPECT_EQ(rule(Le(kMaxHeaderBytes + 1, 8)), Rule::kBounds);
  EXPECT_EQ(rule(RawShard("{}", 0)), std::nullopt);
  auto long_length = RawShard("{}", 0);
  long_length[0] = std::byte{3};
  EXPECT_EQ(rule(long_length), Rule::kContainer);
  // Leading spaces are JSON's (safetensors' own reader wants '{' first).
  EXPECT_EQ(rule(RawShard(" {}", 8)), std::nullopt);
  // Not an object, not JSON, not UTF-8, a dimension not a number,
  // duplicated.
  for (
      const std::string_view header :
      {"[]", "", "{", "{}x", R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]})",
       "{\"\xFF\":1}", R"({"a":{"dtype":"F32","shape":[[1]],"data_offsets":[0,4]}})",
       R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}})"}) {
    EXPECT_EQ(rule(RawShard(header, 8)), Rule::kContainer) << header;
  }
  // Entries: members beside the three are ignored; one missing, mistyped,
  // out of range.
  EXPECT_EQ(
      rule(RawShard(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4],"x":[[1]]}})", 4)),
      std::nullopt);
  for (const std::string_view entry :
       {R"({"dtype":"F32","shape":[1]})", R"({"dtype":1,"shape":[1],"data_offsets":[0,4]})",
        R"({"dtype":"F32","shape":1,"data_offsets":[0,4]})",
        R"({"dtype":"F32","shape":[-1],"data_offsets":[0,4]})",
        R"({"dtype":"F32","shape":[1.5],"data_offsets":[0,4]})",
        R"({"dtype":"F32","shape":[1],"data_offsets":[0,4,8]})",
        R"({"dtype":"F32","shape":[1],"data_offsets":[4,0]})",
        R"({"dtype":"F32","shape":[1],"data_offsets":[0,8]})",
        R"({"dtype":"F32","shape":[1],"data_offsets":[-4,0]})", R"([1])"}) {
    EXPECT_EQ(rule(RawShard(std::format(R"({{"a":{}}})", entry), 4)), Rule::kContainer) << entry;
  }
  for (const std::string_view dtype : {"F4", "F6_E2M3", "C64", "Q4_0", "f32"}) {
    EXPECT_EQ(
        rule(RawShard(
            std::format(R"({{"a":{{"dtype":"{}","shape":[2],"data_offsets":[0,1]}}}})", dtype), 1)),
        Rule::kUnsupported)
        << dtype;
  }
  EXPECT_EQ(rule(Shard({E("a", "F32", {1, 1, 1, 1, 1, 1, 1, 1, 1})})), Rule::kBounds);
  EXPECT_TRUE(
      ParseSafetensors(Shard({E("a", "F32", {1, 1, 1, 1, 1, 1, 1, 1})}), kConfig).has_value());
  EXPECT_EQ(rule(Shard({E("a", "F32", {2, 0})})), std::nullopt);
  const auto empty = ParseSafetensors(Shard({E("a", "F32", {2, 0}), E("b", "F16", {2})}), kConfig);
  ASSERT_TRUE(empty);
  ASSERT_EQ(empty->skipped_tensors.size(), 1U);
  EXPECT_EQ(empty->skipped_tensors[0].name, "a");
  ASSERT_EQ(empty->tensors.size(), 1U);
  EXPECT_EQ(empty->tensors[0].name, "b");
  EXPECT_EQ(
      rule(RawShard(
          R"({"a":{"dtype":"F32","shape":[4294967296,4294967296,2],"data_offsets":[0,4]}})", 4)),
      Rule::kBounds);
  // Names: control characters, too long.
  EXPECT_EQ(rule(Shard({E("a\\u0001", "F32", {1})})), Rule::kContainer);
  // C1's controls too (U+009B, which a terminal may take as CSI); other
  // non-ASCII text is a name.
  EXPECT_EQ(rule(Shard({E("a\\u009b", "F32", {1})})), Rule::kContainer);
  EXPECT_EQ(rule(Shard({E("a\u00a0\u00e9", "F32", {1})})), std::nullopt);
  EXPECT_EQ(rule(Shard({E(std::string(kMaxNameBytes + 1, 'n'), "F32", {1})})), Rule::kContainer);
  EXPECT_TRUE(ParseSafetensors(Shard({E(std::string(kMaxNameBytes, 'n'), "F32", {1})}), kConfig)
                  .has_value());
  // __metadata__ of any kind is not read.
  EXPECT_EQ(rule(Shard({E("a", "F32", {1})}, R"({"k":1})")), std::nullopt);
  EXPECT_EQ(rule(Shard({E("a", "F32", {1})}, R"([])")), std::nullopt);
  // Placement: gaps, a start past 0 and bytes left over describe every
  // tensor; an overlap or data past the end does not.
  const auto two = [&](std::string_view a, std::string_view b) {
    return ParseSafetensors(
        RawShard(std::format(R"({{"a":{{"dtype":"F32","shape":[2],"data_offsets":{}}},)"
                             R"("b":{{"dtype":"F32","shape":[2],"data_offsets":{}}}}})",
                             a, b),
                 24),
        kConfig);
  };
  struct Placed {
    std::string_view a;
    std::string_view b;
    std::int64_t gap;  // b's offset less a's
  };
  for (const auto& [a, b, gap] :
       {Placed{"[0,8]", "[8,16]", 8}, Placed{"[0,8]", "[12,20]", 12},
        Placed{"[4,12]", "[12,20]", 8}, Placed{"[16,24]", "[0,8]", -16}}) {
    const auto c = two(a, b);
    ASSERT_TRUE(c.has_value()) << a << " " << b << ": " << c.error().ToString();
    ASSERT_TRUE(c->FindTensor("a") != nullptr && c->FindTensor("b") != nullptr);
    EXPECT_EQ(static_cast<std::int64_t>(c->FindTensor("b")->extent.offset) -
                  static_cast<std::int64_t>(c->FindTensor("a")->extent.offset),
              gap)
        << a << " " << b;
  }
  EXPECT_EQ(RuleOf(two("[0,8]", "[4,12]")), Rule::kContainer);
  EXPECT_EQ(RuleOf(two("[0,8]", "[20,28]")), Rule::kContainer);
  auto extra = Shard({E("a", "F32", {2})});
  extra.push_back(std::byte{0});
  EXPECT_EQ(rule(extra), std::nullopt);
  auto missing = Shard({E("a", "F32", {2})});
  missing.pop_back();
  EXPECT_EQ(rule(missing), Rule::kContainer);
}

TEST(ImportSafetensorsTest, RefusesConfigs) {
  const auto shard = Shard({E("a", "F32", {1})});
  const auto rule = [&](std::string_view config) {
    return RuleOf(ParseSafetensors(shard, config));
  };
  EXPECT_EQ(rule("{"), Rule::kConfig);
  EXPECT_EQ(rule("[]"), Rule::kConfig);
  EXPECT_EQ(rule("{}"), Rule::kConfig);
  EXPECT_EQ(rule(R"({"model_type":1})"), Rule::kConfig);
  EXPECT_EQ(rule(R"({"model_type":""})"), Rule::kConfig);
  // A diffusers component's _class_name when there is no model_type.
  EXPECT_EQ(rule(R"({"_class_name":"AutoencoderKL"})"), std::nullopt);
  EXPECT_EQ(ParseSafetensors(shard, R"({"_class_name":"V","model_type":"m"})")->architecture, "m");
  EXPECT_EQ(rule(R"({"_class_name":1})"), Rule::kConfig);
  EXPECT_EQ(rule(R"({"model_type":1,"_class_name":"V"})"), Rule::kConfig);
  EXPECT_EQ(rule(R"({"model_type":"a\u0001"})"), Rule::kConfig);
  EXPECT_EQ(rule(std::format(R"({{"model_type":"{}"}})", std::string(201, 'a'))), Rule::kConfig);
  EXPECT_EQ(rule(R"({"model_type":"t","a":1,"a":2})"), Rule::kConfig);
  EXPECT_EQ(rule("{\"model_type\":\"t\",\"x\":\"\xFF\"}"), Rule::kConfig);
  // A dotted member name cannot pose as a nested member: it is left out
  // (transformers reads it only under its literal name), so "a.b" is the
  // nested member's; a member named "" is refused.
  const auto dotted = ParseSafetensors(shard, R"({"model_type":"t","a.b":1,"a":{"b":2}})");
  ASSERT_TRUE(dotted);
  ASSERT_NE(dotted->FindValue("a.b"), nullptr);
  EXPECT_EQ(std::get<std::int64_t>(*dotted->FindValue("a.b")), 2);
  EXPECT_EQ(rule(R"({"model_type":"t","":{"a":1}})"), Rule::kConfig);
  // Nesting at most 32.
  const auto nested = [](std::size_t inner) {  // the root and `inner` objects in it
    std::string s = R"({"model_type":"t","x":)";
    for (std::size_t i = 1; i < inner; ++i) {
      s += R"({"x":)";
    }
    return s + "{}" + std::string(inner, '}');
  };
  EXPECT_EQ(rule(nested(kMaxConfigDepth)), Rule::kConfig);
  EXPECT_EQ(rule(nested(kMaxConfigDepth - 1)), std::nullopt);
  // Keys past their cap; a document past its cap.
  EXPECT_EQ(rule(std::format(R"({{"model_type":"t","{}":1}})", std::string(kMaxKeyBytes + 1, 'k'))),
            Rule::kBounds);
  EXPECT_EQ(
      rule(std::format(R"({{"model_type":"t","s":"{}"}})", std::string(kMaxConfigBytes, 's'))),
      Rule::kBounds);
}

// ---------------------------------------------------------------- quantization

// A ModelOpt NVFP4 linear of N rows and K inputs: codes, block scales, a
// tensor scale and an input scale.
std::vector<Entry> Nvfp4(std::string_view module, std::uint64_t n, std::uint64_t k,
                         bool tensor_scale = true, bool input_scale = true) {
  std::vector<Entry> out = {E(std::format("{}.weight", module), "U8", {n, k / 2}),
                            E(std::format("{}.weight_scale", module), "F8_E4M3", {n, k / 16})};
  if (tensor_scale) {
    out.push_back(E(std::format("{}.weight_scale_2", module), "F32", {}));
  }
  if (input_scale) {
    out.push_back(E(std::format("{}.input_scale", module), "F32", {}));
  }
  return out;
}

std::vector<Entry> Mxfp8(std::string_view module, std::uint64_t n, std::uint64_t k,
                         std::string scale_dtype = "U8") {
  return {E(std::format("{}.weight", module), "F8_E4M3", {n, k}),
          E(std::format("{}.weight_scale", module), std::move(scale_dtype), {n, k / 32})};
}

std::vector<Entry> Mxfp4(std::string_view module, std::uint64_t n, std::uint64_t k,
                         std::string scale_dtype = "U8") {
  return {E(std::format("{}.weight", module), "U8", {n, k / 2}),
          E(std::format("{}.weight_scale", module), std::move(scale_dtype), {n, k / 32})};
}

std::vector<Entry> Join(std::initializer_list<std::vector<Entry>> parts) {
  std::vector<Entry> out;
  for (const auto& p : parts) {
    out.insert(out.end(), p.begin(), p.end());
  }
  return out;
}

const Tensor& Named(const Checkpoint& c, std::string_view name) {
  const Tensor* t = c.FindTensor(name);
  EXPECT_NE(t, nullptr) << name;
  return t != nullptr ? *t : c.tensors.front();
}

constexpr std::string_view kNvfp4Hf =
    R"({"producer":{"name":"modelopt","version":"0.1"},"quantization":{"quant_algo":"NVFP4","group_size":16,"kv_cache_quant_algo":null,"exclude_modules":["lm_head","model.layers.*.mlp.gate"]}})";

TEST(ImportQuantizationTest, PairsModelOptNvfp4) {
  const auto shard = Shard(Join({Nvfp4("model.layers.0.mlp.down_proj", 4, 64),
                                 {E("lm_head.weight", "BF16", {8, 64}),
                                  E("model.layers.0.mlp.gate.weight", "BF16", {4, 64})}}));
  const auto c = ParseSafetensors(shard, kConfig, kNvfp4Hf);
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  EXPECT_EQ(c->quantization, "modelopt NVFP4");
  const format::TensorFormat want{.encoding = Encoding::kNvfp4,
                                  .params = {.tensor_scale = true},
                                  .layout = Layout::kSplit,
                                  .shape = {.ne = {64, 4, 1, 1}, .rank = 2}};
  const Tensor& codes = Named(*c, "model.layers.0.mlp.down_proj.weight");
  EXPECT_EQ(codes.format, want);
  EXPECT_EQ(codes.part, PartRole::kCodes);
  EXPECT_EQ(Named(*c, "model.layers.0.mlp.down_proj.weight_scale").format, want);
  EXPECT_EQ(Named(*c, "model.layers.0.mlp.down_proj.weight_scale").part, PartRole::kBlockScales);
  EXPECT_EQ(Named(*c, "model.layers.0.mlp.down_proj.weight_scale_2").part, PartRole::kTensorScale);
  EXPECT_EQ(Named(*c, "model.layers.0.mlp.down_proj.input_scale").format.encoding, Encoding::kF32);
  EXPECT_EQ(Named(*c, "lm_head.weight").format.encoding, Encoding::kBF16);
  // As the mapping sees them.
  const spec::Source s = SourceOf(*c);
  const auto found = std::ranges::find(s.tensors, "model.layers.0.mlp.down_proj.weight_scale",
                                       &spec::SourceTensor::name);
  ASSERT_NE(found, s.tensors.end());
  EXPECT_EQ(found->part, PartRole::kBlockScales);
  EXPECT_EQ(found->format, want);
  // W4A16 without a tensor scale.
  const auto w4a16 =
      ParseSafetensors(Shard(Nvfp4("m", 4, 64, false, false)), kConfig,
                       R"({"quantization":{"quant_algo":"W4A16_NVFP4","group_size":16}})");
  ASSERT_TRUE(w4a16.has_value()) << w4a16.error().ToString();
  EXPECT_FALSE(Named(*w4a16, "m.weight").format.params.tensor_scale);
}

TEST(ImportQuantizationTest, NarrowTensorScalesRetainPhysicalSourceDescription) {
  for (const auto dtype : {"BF16", "F16"}) {
    auto entries = Nvfp4("m", 4, 64, false, false);
    entries.push_back(E("m.weight_scale_2", dtype, {1}));
    const auto checkpoint = ParseSafetensors(Shard(entries), kConfig, kNvfp4Hf);
    ASSERT_TRUE(checkpoint) << checkpoint.error().ToString();
    const auto& scale = Named(*checkpoint, "m.weight_scale_2");
    EXPECT_EQ(scale.scalar_storage,
              dtype == std::string_view("BF16") ? Encoding::kBF16 : Encoding::kF16);
    EXPECT_EQ(scale.extent.bytes, 2U);
    EXPECT_EQ(SourcePartBytes(scale), 2U);
    const auto parts = format::PartsOf(scale.format);
    ASSERT_TRUE(parts);
    EXPECT_EQ(parts->Find(PartRole::kTensorScale)->bytes, 4U);
    EXPECT_EQ(scale.format, Named(*checkpoint, "m.weight").format);
    entries.back() = E("m.weight_scale_2", dtype, {2});
    EXPECT_FALSE(ParseSafetensors(Shard(entries), kConfig, kNvfp4Hf));
  }
}

// ModelOpt's parameter groups (Inkling 2's hf_quant_config.json): each
// listed tensor's scheme by its group's compute dtype, refining config.json's
// single NVFP4; stacked NVFP4 experts take their tensor scale amax[e] /
// denominator (ScalarFold::kDivide), a fused w13 de-interleaved per plane.
constexpr std::string_view kGroupsConfig =
    R"({"model_type":"test","num_layers":2,"quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4"}})";
std::string GroupsHf(std::string_view nvfp4_extra = {},
                     std::string_view mxfp8_tensors = R"(["x.w13_weight"])") {
  return std::format(
      R"({{"quant_method":"inkling2","model":{{"parameter_groups":[)"
      R"({{"compute_dtype":"float32","weight_transform":"cast","weight_block_shape":[],"tensors":["q"]}},)"
      R"({{"compute_dtype":"nvfp4","weight_block_shape":[1,16],"weight_scale_format":"amax_denominator",)"
      R"("weight_transform":"nvfp4_nearest","tensors":["m.w13_weight","m.w2_weight"{}]}},)"
      R"({{"compute_dtype":"mxfp8","weight_block_shape":[32,32],"tensors":{}}}]}},)"
      R"("mtp":{{"parameter_groups":[{{"compute_dtype":"bfloat16","weight_transform":"cast",)"
      R"("tensors":["fuse_weight"]}}]}}}})",
      nvfp4_extra, mxfp8_tensors);
}
std::vector<Entry> GroupExperts(std::string_view stem, std::uint64_t e, std::uint64_t n,
                                std::uint64_t k, bool nvfp4) {
  const std::string w = std::format("{}_weight", stem);
  if (!nvfp4) return {E(w, "F8_E4M3", {e, n, k}), E(w + "_scale", "U8", {e, n, k / 32})};
  return {E(w, "U8", {e, n, k / 2}), E(w + "_scale", "F8_E4M3", {e, n, k / 16}),
          E(w + "_amax", "F32", {e}), E(w + "_outer_scale_denominator", "F32", {1})};
}

TEST(ImportQuantizationTest, ParameterGroupsReadStackedExpertsByTheirGroupsScheme) {
  constexpr std::uint64_t kE = 2, kN = 8, kK = 32;
  const auto entries = Join({GroupExperts("m.w13", kE, kN, kK, true),
                             GroupExperts("m.w2", kE, kN / 2, kK / 2, true),
                             GroupExperts("x.w13", kE, kN, kK, false),
                             {E("q", "F32", {4}), E("d.weight", "BF16", {4, 4})}});
  const auto c = ParseSafetensors(Shard(entries), kGroupsConfig, GroupsHf());
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  const auto index = [&](std::string_view name) {
    const auto at = std::ranges::find(c->tensors, name, &Tensor::name);
    EXPECT_NE(at, c->tensors.end()) << name;
    return static_cast<std::size_t>(at - c->tensors.begin());
  };
  // NVFP4 w13: the logical [K, N, E] table, codes and scales relaid plane by
  // plane (k = N / 2 row pairs of each part's row bytes), the amax its
  // tensor scale divided by the denominator, which is consumed.
  const format::TensorFormat nv{.encoding = Encoding::kNvfp4,
                                .params = {.tensor_scale = true},
                                .layout = Layout::kSplit,
                                .shape = {.ne = {kK, kN, kE, 1}, .rank = 3}};
  const Tensor& codes = Named(*c, "m.w13.weight");
  EXPECT_EQ(codes.format, nv);
  EXPECT_EQ(codes.part, PartRole::kCodes);
  EXPECT_TRUE(codes.experts);
  ASSERT_TRUE(codes.affine_pack);
  EXPECT_EQ(codes.affine_pack->kind, AffinePackKind::kDeinterleavePlanes);
  EXPECT_EQ(codes.affine_pack->k, kN / 2);
  EXPECT_EQ(codes.affine_pack->n, kK / 2);
  EXPECT_EQ(codes.affine_pack->scale_bytes, 1U);
  EXPECT_EQ(codes.affine_pack->planes, kE);
  EXPECT_EQ(SourcePartBytes(codes), codes.extent.bytes);
  const Tensor& scales = Named(*c, "m.w13.weight_scale");
  EXPECT_EQ(scales.part, PartRole::kBlockScales);
  ASSERT_TRUE(scales.affine_pack);
  EXPECT_EQ(scales.affine_pack->kind, AffinePackKind::kDeinterleavePlanes);
  EXPECT_EQ(scales.affine_pack->n, kK / 16);
  EXPECT_EQ(SourcePartBytes(scales), scales.extent.bytes);
  const Tensor& amax = Named(*c, "m.w13.weight_scale_2");
  EXPECT_EQ(amax.format, nv);
  EXPECT_EQ(amax.part, PartRole::kTensorScale);
  EXPECT_FALSE(amax.experts);
  EXPECT_EQ(amax.scalar_storage, Encoding::kF32);
  EXPECT_EQ(amax.scalar_fold, ScalarFold::kDivide);
  EXPECT_EQ(amax.scalar_divisor_tensor, index("m.w13_weight_outer_scale_denominator"));
  EXPECT_FALSE(amax.scalar_divisor);  // read at planning, not by the reader
  EXPECT_EQ(SourcePartBytes(amax), 4 * kE);
  EXPECT_TRUE(Named(*c, "m.w13_weight_outer_scale_denominator").divisor);
  // w2 is not fused: its rows stay.
  EXPECT_FALSE(Named(*c, "m.w2.weight").affine_pack);
  EXPECT_FALSE(Named(*c, "m.w2.weight_scale").affine_pack);
  EXPECT_EQ(Named(*c, "m.w2.weight").format.shape.ne[0], kK / 2);
  // MXFP8 experts (UE8M0 1 x 32 scales), fused too; no tensor scale.
  const Tensor& fp8 = Named(*c, "x.w13.weight");
  EXPECT_EQ(fp8.format.encoding, Encoding::kMxfp8);
  EXPECT_FALSE(fp8.format.params.tensor_scale);
  EXPECT_EQ(fp8.format.shape.ne[2], kE);
  ASSERT_TRUE(fp8.affine_pack);
  EXPECT_EQ(fp8.affine_pack->n, kK);
  EXPECT_EQ(Named(*c, "x.w13.weight_scale").affine_pack->n, kK / 32);
  // A cast group's tensors and unlisted ones stay as stored.
  EXPECT_EQ(Named(*c, "q").format.encoding, Encoding::kF32);
  EXPECT_EQ(Named(*c, "d.weight").format.encoding, Encoding::kBF16);
  // A listed tensor this file lacks is another file's (the drafter's).
  EXPECT_TRUE(ParseSafetensors(Shard(entries), kGroupsConfig, GroupsHf(R"(,"z.w2_weight")")));
}

TEST(ImportQuantizationTest, ParameterGroupsRefuseWhatTheyCannotDescribe) {
  const auto entries =
      Join({GroupExperts("m.w13", 2, 8, 32, true), GroupExperts("m.w2", 2, 4, 16, true),
            GroupExperts("x.w13", 2, 8, 32, false)});
  const auto rule = [](const std::vector<Entry>& es, std::string_view config,
                       const std::string& hf) {
    return RuleOf(ParseSafetensors(Shard(es), config, hf));
  };
  EXPECT_EQ(rule(entries, kGroupsConfig, GroupsHf()), std::nullopt);
  const auto replaced = [](std::string hf, std::string_view from, std::string_view to) {
    const auto at = hf.find(from);
    EXPECT_NE(at, std::string::npos) << from;
    if (at != std::string::npos) hf.replace(at, from.size(), to);
    return hf;
  };
  // Other NVFP4 blocks or scale formats; an undescribed compute dtype.
  EXPECT_EQ(rule(entries, kGroupsConfig, replaced(GroupsHf(), "[1,16]", "[1,32]")),
            Rule::kUnsupported);
  EXPECT_EQ(rule(entries, kGroupsConfig, replaced(GroupsHf(), "amax_denominator", "e4m3")),
            Rule::kUnsupported);
  EXPECT_EQ(rule(entries, kGroupsConfig,
                 replaced(GroupsHf(), R"("compute_dtype":"float32","weight_transform":"cast")",
                          R"("compute_dtype":"int4","weight_transform":"awq")")),
            Rule::kUnsupported);
  // A tensor in two groups; groups or tensors that are not lists or names.
  EXPECT_EQ(rule(entries, kGroupsConfig, GroupsHf({}, R"(["x.w13_weight","m.w2_weight"])")),
            Rule::kConfig);
  // A cast group's tensor listed by a quantized group too, either order.
  EXPECT_EQ(rule(entries, kGroupsConfig, GroupsHf(R"(,"q")")), Rule::kConfig);
  EXPECT_EQ(rule(entries, kGroupsConfig, GroupsHf({}, R"(["x.w13_weight","fuse_weight"])")),
            Rule::kConfig);
  EXPECT_EQ(rule(entries, kGroupsConfig, GroupsHf({}, R"([7])")), Rule::kConfig);
  EXPECT_EQ(rule(entries, kGroupsConfig, GroupsHf({}, R"("x.w13_weight")")), Rule::kConfig);
  EXPECT_EQ(rule(entries, kGroupsConfig, R"({"model":{"parameter_groups":{}}})"), Rule::kConfig);
  // A known method's description is its own, a stray groups section aside.
  EXPECT_EQ(
      rule(entries, kGroupsConfig,
           R"({"quant_method":"gptq","bits":4,"group_size":128,"x":{"parameter_groups":[]}})"),
      Rule::kConfig);
  // config.json naming no ModelOpt scheme the groups have.
  EXPECT_EQ(
      rule(
          entries,
          R"({"model_type":"test","quantization_config":{"quant_method":"modelopt","quant_algo":"FP8"}})",
          GroupsHf()),
      Rule::kConfig);
  EXPECT_EQ(
      rule(
          entries,
          R"({"model_type":"test","quantization_config":{"quant_method":"awq","bits":4,"group_size":128}})",
          GroupsHf()),
      Rule::kConfig);
  // Experts without their parts, of other dtypes or shapes.
  const auto without = [&](std::string_view name) {
    auto es = entries;
    std::erase_if(es, [&](const Entry& e) { return e.name == name; });
    return es;
  };
  const auto with = [&](std::string_view name, const Entry& entry) {
    auto es = entries;
    for (auto& e : es)
      if (e.name == name) e = entry;
    return es;
  };
  for (const auto* missing : {"m.w13_weight_scale", "m.w13_weight_amax",
                              "m.w13_weight_outer_scale_denominator", "x.w13_weight_scale"})
    EXPECT_EQ(rule(without(missing), kGroupsConfig, GroupsHf()), Rule::kQuantization) << missing;
  for (const auto& entry : std::vector<Entry>{
           E("m.w13_weight_amax", "BF16", {2}),
           E("m.w13_weight_amax", "F32", {3}),
           E("m.w13_weight_outer_scale_denominator", "F32", {2}),
           E("m.w13_weight_outer_scale_denominator", "BF16", {1}),
           E("m.w13_weight", "F8_E4M3", {2, 8, 16}),
           E("m.w13_weight", "U8", {2, 8, 8}),
           E("m.w13_weight", "U8", {16, 16}),
           E("m.w13_weight_scale", "U8", {2, 8, 2}),
           E("x.w13_weight", "F8_E4M3", {2, 8, 48}),
           E("x.w13_weight_scale", "F32", {2, 8, 1}),
       })
    EXPECT_EQ(rule(with(entry.name, entry), kGroupsConfig, GroupsHf()), Rule::kQuantization)
        << entry.name << " " << entry.dtype << " " << ShapeText(entry.shape);
  // A fused w13 of an odd row count cannot be split into its halves.
  EXPECT_EQ(rule(Join({GroupExperts("m.w13", 2, 7, 32, true), GroupExperts("m.w2", 2, 4, 16, true),
                       GroupExperts("x.w13", 2, 8, 32, false)}),
                 kGroupsConfig, GroupsHf()),
            Rule::kQuantization);
  // A listed quantized tensor that is not a `_weight`.
  auto renamed = entries;
  renamed.push_back(E("m.bias", "U8", {2, 8, 16}));
  EXPECT_EQ(rule(renamed, kGroupsConfig, GroupsHf(R"(,"m.bias")")), Rule::kQuantization);
}

TEST(ImportQuantizationTest, PairsMxfp8AndMixedPrecision) {
  const std::string config =
      R"({"model_type":"t","quantization_config":{"quant_method":"modelopt","quant_algo":"MXFP8","group_size":32}})";
  const auto mx = ParseSafetensors(Shard(Mxfp8("q_proj", 4, 64)), config);
  ASSERT_TRUE(mx.has_value()) << mx.error().ToString();
  EXPECT_EQ(Named(*mx, "q_proj.weight").format,
            (format::TensorFormat{.encoding = Encoding::kMxfp8,
                                  .layout = Layout::kSplit,
                                  .shape = {.ne = {64, 4, 1, 1}, .rank = 2}}));
  EXPECT_EQ(Named(*mx, "q_proj.weight_scale").part, PartRole::kBlockScales);
  EXPECT_TRUE(ParseSafetensors(Shard(Mxfp8("q_proj", 4, 64, "F8_E8M0")), config).has_value());

  // Per module, as Qwen3.8's checkpoint: the experts by their ancestor, a
  // linear by its own name, n-gram-like row shards by their dtypes, with
  // their table's one tensor scale; a norm beside the linear stays dense.
  const std::string mixed = R"({"quant_method":"modelopt","quant_algo":"MIXED_PRECISION",
    "quantized_layers":{"layers.0.mlp.experts":{"quant_algo":"NVFP4","group_size":16},
                        "layers.0.attn.q_proj":{"quant_algo":"MXFP8","group_size":32}},
    "config_groups":{},"ignore":[]})";
  const auto shard = Shard(Join(
      {Nvfp4("layers.0.mlp.experts.0.up_proj", 4, 32),
       Nvfp4("layers.0.mlp.experts.1.up_proj", 4, 32),
       Mxfp8("layers.0.attn.q_proj", 8, 32),
       Nvfp4("ngram.shard_0", 6, 160, false, false),
       Nvfp4("ngram.shard_1", 6, 160, false, false),
       {E("ngram.weight_scale_2", "F32", {1}), E("layers.0.attn.q_norm.weight", "BF16", {8})}}));
  const auto c = ParseSafetensors(
      shard, std::format(R"({{"model_type":"t","quantization_config":{}}})", mixed), mixed);
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  EXPECT_EQ(c->quantization, "modelopt MIXED_PRECISION");
  EXPECT_EQ(Named(*c, "layers.0.mlp.experts.1.up_proj.weight").format.encoding, Encoding::kNvfp4);
  EXPECT_EQ(Named(*c, "layers.0.attn.q_proj.weight").format.encoding, Encoding::kMxfp8);
  const Tensor& ngram = Named(*c, "ngram.shard_0.weight");
  EXPECT_EQ(ngram.format.encoding, Encoding::kNvfp4);
  EXPECT_EQ(ngram.format.shape.ne[0], 160U);
  EXPECT_TRUE(ngram.format.params.tensor_scale);
  EXPECT_EQ(Named(*c, "ngram.shard_1.weight_scale").format, ngram.format);
  EXPECT_EQ(Named(*c, "ngram.weight_scale_2").format, ngram.format);
  EXPECT_EQ(Named(*c, "ngram.weight_scale_2").part, PartRole::kTensorScale);
  EXPECT_EQ(Named(*c, "layers.0.attn.q_norm.weight").format.encoding, Encoding::kBF16);
  // A tensor scale stays the module's own: one beside block scales is not
  // inherited; one shared by weights of different formats is refused.
  const auto own = ParseSafetensors(
      Shard(Join({Nvfp4("t", 4, 32, true, false), Nvfp4("t.shard_0", 4, 32, false, false)})),
      kConfig, R"({"quantization":{"quant_algo":"NVFP4","group_size":16}})");
  ASSERT_TRUE(own.has_value()) << own.error().ToString();
  EXPECT_FALSE(Named(*own, "t.shard_0.weight").format.params.tensor_scale);
  EXPECT_EQ(Named(*own, "t.weight_scale_2").format, Named(*own, "t.weight").format);
  EXPECT_EQ(RuleOf(ParseSafetensors(Shard(Join({Nvfp4("u.shard_0", 4, 32, false, false),
                                                Nvfp4("u.shard_1", 6, 32, false, false),
                                                {E("u.weight_scale_2", "F32", {})}})),
                                    kConfig,
                                    R"({"quantization":{"quant_algo":"NVFP4","group_size":16}})")),
            Rule::kQuantization);
}

// ModelOpt FP8 beside NVFP4 in a MIXED_PRECISION export (Ornith 1.5's NVFP4
// checkpoint, slice F2): the FP8 module's weight and its one scalar F32 scale
// are one fp8_scaled tensor with a single block the size of the matrix, its
// activation scale stays a dense tensor of its own and declares FP8
// activations (fp8_inputs, NV4P); a module the config does not list as FP8
// keeps its scalar scale dense, as before.
TEST(ImportQuantizationTest, PairsModelOptFp8WithOneScalarScale) {
  const std::string mixed = R"({"quant_method":"modelopt","quant_algo":"MIXED_PRECISION",
    "quantized_layers":{"layers.0.attn.q_proj":{"quant_algo":"FP8"},
                        "layers.0.mlp.experts":{"quant_algo":"W4A16_NVFP4","group_size":16}},
    "config_groups":{},"ignore":[]})";
  const auto config = [&](std::string_view q) {
    return std::format(R"({{"model_type":"t","quantization_config":{}}})", q);
  };
  const auto parse = [&](std::vector<Entry> entries) {
    return ParseSafetensors(Shard(std::move(entries)), config(mixed), mixed);
  };
  const auto ok = parse({E("layers.0.attn.q_proj.weight", "F8_E4M3", {8, 32}),
                         E("layers.0.attn.q_proj.weight_scale", "F32", {}),
                         E("layers.0.attn.q_proj.input_scale", "F32", {}),
                         E("layers.0.attn.k_proj.weight", "F8_E4M3", {4, 32}),
                         E("layers.0.attn.k_proj.weight_scale", "F32", {})});
  ASSERT_TRUE(ok.has_value()) << ok.error().ToString();
  const Tensor& weight = Named(*ok, "layers.0.attn.q_proj.weight");
  EXPECT_EQ(weight.format.encoding, Encoding::kFp8Scaled);
  EXPECT_EQ(weight.format.shape.ne[0], 32U);
  EXPECT_EQ(weight.format.shape.ne[1], 8U);
  EXPECT_EQ(weight.format.params.block_rows, 8U);
  EXPECT_EQ(weight.format.params.block_cols, 32U);
  EXPECT_EQ(weight.part, PartRole::kCodes);
  EXPECT_EQ(weight.extent.bytes, 256U);
  const Tensor& scale = Named(*ok, "layers.0.attn.q_proj.weight_scale");
  EXPECT_EQ(scale.format, weight.format);
  EXPECT_EQ(scale.part, PartRole::kBlockScales);
  EXPECT_EQ(scale.extent.bytes, 4U);
  EXPECT_EQ(scale.dims, (std::vector<std::uint64_t>{1, 1}));
  EXPECT_NE(Named(*ok, "layers.0.attn.q_proj.input_scale").format, weight.format);
  // NV4P: its static input_scale declares FP8 activations (W8A8).
  EXPECT_TRUE(weight.format.params.fp8_inputs);
  // k_proj is not listed: its scalar scale is a tensor of its own.
  EXPECT_NE(Named(*ok, "layers.0.attn.k_proj.weight").format.encoding, Encoding::kFp8Scaled);

  // Top-level quant_algo FP8: every module with a scalar scale is one block.
  const std::string root = R"({"quant_method":"modelopt","quant_algo":"FP8"})";
  const auto top =
      ParseSafetensors(Shard({E("m.weight", "F8_E4M3", {8, 32}), E("m.weight_scale", "F32", {})}),
                       std::format(R"({{"model_type":"t","quantization_config":{}}})", root), root);
  ASSERT_TRUE(top.has_value()) << top.error().ToString();
  EXPECT_EQ(Named(*top, "m.weight").format.encoding, Encoding::kFp8Scaled);
  EXPECT_EQ(Named(*top, "m.weight").format.params.block_rows, 8U);
  // Without an input_scale it declares no FP8 activations (W8A16).
  EXPECT_FALSE(Named(*top, "m.weight").format.params.fp8_inputs);

  // F16/BF16 scalar scales are accepted (folded to F32); non-float scales,
  // non-scalar scales, or codes that are not E4M3 are refused.
  EXPECT_TRUE(parse({E("layers.0.attn.q_proj.weight", "F8_E4M3", {8, 32}),
                     E("layers.0.attn.q_proj.weight_scale", "F16", {})})
                  .has_value());
  EXPECT_EQ(RuleOf(parse({E("layers.0.attn.q_proj.weight", "F8_E4M3", {8, 32}),
                          E("layers.0.attn.q_proj.weight_scale", "I32", {})})),
            Rule::kQuantization);
  EXPECT_EQ(RuleOf(parse({E("layers.0.attn.q_proj.weight", "F8_E4M3", {8, 32}),
                          E("layers.0.attn.q_proj.weight_scale", "F32", {8})})),
            Rule::kQuantization);
  EXPECT_EQ(RuleOf(parse({E("layers.0.attn.q_proj.weight", "BF16", {8, 32}),
                          E("layers.0.attn.q_proj.weight_scale", "F32", {})})),
            Rule::kQuantization);
}

TEST(ImportQuantizationTest, PairsHfBlockFp8WithInverseF32ScaleGrid) {
  const std::string config = R"({"model_type":"t","quantization_config":
    {"quant_method":"fp8","weight_block_size":[3,2],"activation_scheme":"dynamic"}})";
  const std::vector<Entry> entries = {E("m.weight", "F8_E4M3", {5, 5}),
                                      E("m.weight_scale_inv", "F32", {2, 3}),
                                      E("norm.weight", "BF16", {5})};
  const auto checkpoint = ParseSafetensors(Shard(entries), config);
  ASSERT_TRUE(checkpoint) << checkpoint.error().ToString();
  const auto& weight = Named(*checkpoint, "m.weight");
  const auto& scale = Named(*checkpoint, "m.weight_scale_inv");
  EXPECT_EQ(weight.format.encoding, Encoding::kFp8Scaled);
  EXPECT_EQ(weight.format.params.block_rows, 3U);
  EXPECT_EQ(weight.format.params.block_cols, 2U);
  // `activation_scheme: dynamic` declares the W8A8 inputs (FP8P), as does
  // no scheme (transformers' default); "static" does not.
  EXPECT_TRUE(weight.format.params.fp8_inputs);
  for (const auto& [qc, declared] :
       {std::pair{R"({"quant_method":"fp8","weight_block_size":[3,2]})", true},
        std::pair{
            R"({"quant_method":"fp8","weight_block_size":[3,2],"activation_scheme":"static"})",
            false}}) {
    const auto other = ParseSafetensors(
        Shard(entries), std::format(R"({{"model_type":"t","quantization_config":{}}})", qc));
    ASSERT_TRUE(other) << other.error().ToString();
    EXPECT_EQ(Named(*other, "m.weight").format.params.fp8_inputs, declared) << qc;
  }
  EXPECT_EQ(weight.part, PartRole::kCodes);
  EXPECT_EQ(weight.dtype, "F8_E4M3");
  EXPECT_EQ(weight.extent.bytes, 25U);
  EXPECT_EQ(scale.format, weight.format);
  EXPECT_EQ(scale.part, PartRole::kBlockScales);
  EXPECT_EQ(scale.dtype, "F32");
  EXPECT_EQ(scale.dims, (std::vector<std::uint64_t>{2, 3}));
  EXPECT_EQ(scale.extent.bytes, 24U);
  EXPECT_EQ(Named(*checkpoint, "norm.weight").format.encoding, Encoding::kBF16);

  const auto rule = [&](std::vector<Entry> malformed,
                        std::string_view qc =
                            R"({"quant_method":"fp8","weight_block_size":[3,2]})") {
    return RuleOf(
        ParseSafetensors(Shard(std::move(malformed)),
                         std::format(R"({{"model_type":"t","quantization_config":{}}})", qc)));
  };
  EXPECT_EQ(rule({E("m.weight", "F8_E4M3", {5, 5}), E("m.weight_scale_inv", "F32", {3, 2})}),
            Rule::kQuantization);
  // BF16 or F16 block scales (Qwen3.8-27B-FP8's) are accepted, stored
  // narrower than the F32 part they widen to; other dtypes are refused.
  for (const std::string_view dtype : {"BF16", "F16"}) {
    const auto narrow =
        ParseSafetensors(Shard({E("m.weight", "F8_E4M3", {5, 5}),
                                E("m.weight_scale_inv", std::string(dtype), {2, 3})}),
                         config);
    ASSERT_TRUE(narrow) << narrow.error().ToString();
    const auto& s = Named(*narrow, "m.weight_scale_inv");
    EXPECT_EQ(s.part, PartRole::kBlockScales);
    EXPECT_EQ(s.extent.bytes, 12U);
    EXPECT_EQ(s.scalar_storage, dtype == "BF16" ? Encoding::kBF16 : Encoding::kF16);
    EXPECT_EQ(SourcePartBytes(s), 12U);
  }
  EXPECT_EQ(rule({E("m.weight", "F8_E4M3", {5, 5}), E("m.weight_scale_inv", "U8", {2, 3})}),
            Rule::kQuantization);
  EXPECT_EQ(rule({E("m.weight", "F8_E4M3", {5, 5}), E("m.weight_scale_inv", "F32", {2, 3}),
                  E("m.weight_scale", "F32", {2, 3})}),
            Rule::kQuantization);
  EXPECT_EQ(rule({E("m.weight", "F8_E4M3", {5, 5}), E("m.weight_scale_inv", "F32", {2, 0})}),
            Rule::kQuantization);
  EXPECT_EQ(rule({E("m.weight", "F8_E4M3", {5, 5}), E("m.weight_scale_inv", "F32", {2, 3})},
                 R"({"quant_method":"fp8","weight_block_size":[0,2]})"),
            Rule::kConfig);
  EXPECT_NE(rule({E("m.weight", "F8_E4M3", {5, 5}), E("m.weight_scale_inv", "F32", {2, 3}),
                  E("m.weight_scale_inv", "F32", {2, 3})}),
            std::nullopt);
}

TEST(ImportQuantizationTest, PairsModelOptMxfp4AlgorithmsAndInference) {
  const format::TensorFormat want{.encoding = Encoding::kMxfp4,
                                  .layout = Layout::kSplit,
                                  .shape = {.ne = {64, 4, 1, 1}, .rank = 2}};
  for (const std::string_view algorithm : {"MXFP4", "W4A16_MXFP4", "W4A8_MXFP4_FP8"}) {
    const auto quant =
        std::format(R"({{"quantization":{{"quant_algo":"{}","group_size":32}}}})", algorithm);
    const auto checkpoint = ParseSafetensors(
        Shard(Join({Mxfp4("m", 4, 64, "F8_E8M0"), {E("m.input_scale", "F32", {1})}})), kConfig,
        quant);
    ASSERT_TRUE(checkpoint) << algorithm << ": " << checkpoint.error().ToString();
    EXPECT_EQ(Named(*checkpoint, "m.weight").format, want);
    EXPECT_EQ(Named(*checkpoint, "m.weight").part, PartRole::kCodes);
    EXPECT_EQ(Named(*checkpoint, "m.weight_scale").format, want);
    EXPECT_EQ(Named(*checkpoint, "m.weight_scale").part, PartRole::kBlockScales);
    EXPECT_EQ(Named(*checkpoint, "m.input_scale").format.encoding, Encoding::kF32);
  }

  const std::string mixed = R"({"quant_method":"modelopt","quant_algo":"MIXED_PRECISION",
    "quantized_layers":{"layers.0.a":{"quant_algo":"MXFP4","group_size":32},
                        "layers.0.b":{"quant_algo":"W4A16_MXFP4","group_size":32},
                        "layers.0.c":{"quant_algo":"W4A8_MXFP4_FP8","group_size":32}}})";
  const auto mixed_checkpoint =
      ParseSafetensors(Shard(Join({Mxfp4("layers.0.a", 4, 64), Mxfp4("layers.0.b", 4, 64),
                                   Mxfp4("layers.0.c", 4, 64), Mxfp4("layers.0.unlisted", 4, 64)})),
                       kConfig, mixed);
  ASSERT_TRUE(mixed_checkpoint) << mixed_checkpoint.error().ToString();
  for (const std::string_view module :
       {"layers.0.a", "layers.0.b", "layers.0.c", "layers.0.unlisted"}) {
    EXPECT_EQ(Named(*mixed_checkpoint, std::format("{}.weight", module)).format, want);
  }

  const auto excluded = ParseSafetensors(
      Shard(Join({Mxfp4("kept", 4, 64), Mxfp4("excluded", 4, 64)})), kConfig,
      R"({"quantization":{"quant_algo":"MXFP4","group_size":32,"exclude_modules":["excluded"]}})");
  ASSERT_TRUE(excluded) << excluded.error().ToString();
  EXPECT_EQ(Named(*excluded, "excluded.weight").format, want);
}

TEST(ImportQuantizationTest, RefusesMalformedModelOptMxfp4Parts) {
  const auto rule = [](std::vector<Entry> entries,
                       std::string_view quant =
                           R"({"quantization":{"quant_algo":"MXFP4","group_size":32}})") {
    return RuleOf(ParseSafetensors(Shard(entries), kConfig, quant));
  };
  EXPECT_EQ(rule(Mxfp4("m", 4, 64), R"({"quantization":{"quant_algo":"MXFP4","group_size":16}})"),
            Rule::kConfig);
  EXPECT_EQ(rule({E("m.weight", "F16", {4, 32}), E("m.weight_scale", "U8", {4, 2})}),
            Rule::kQuantization);
  EXPECT_EQ(rule({E("m.weight", "U8", {4, 32}), E("m.weight_scale", "F8_E4M3", {4, 2})}),
            Rule::kQuantization);
  // Same payload byte count as the valid [4, 2] scales, but incompatible
  // physical dimensions; sizes alone must not make this pair valid.
  EXPECT_EQ(rule({E("m.weight", "U8", {4, 32}), E("m.weight_scale", "U8", {2, 4})}),
            Rule::kQuantization);
  EXPECT_EQ(rule({E("m.weight", "U8", {4, 32}), E("m.weight_scale", "U8", {4, 2}),
                  E("m.weight_scale_2", "F32", {})}),
            Rule::kQuantization);
  EXPECT_EQ(rule({E("m.weight", "U8", {4, 32}), E("m.weight_scale", "U8", {4, 1})}),
            Rule::kQuantization);
  EXPECT_EQ(rule({E("m.weight", "U8", {4, 32}), E("m.weight_scale", "U8", {4, 2, 1})}),
            Rule::kQuantization);
  EXPECT_EQ(rule({E("m.weight", "U8", {4, 32}), E("m.weight_scale", "U8", {4, 0})}),
            Rule::kQuantization);
  EXPECT_EQ(rule({E("m.weight", "U8", {4, 24}), E("m.weight_scale", "U8", {4, 1})}),
            Rule::kQuantization);
}

TEST(ImportQuantizationTest, RefusesPartsThatDoNotPair) {
  const auto rule = [](const std::vector<Entry>& entries, std::string_view hf = kNvfp4Hf) {
    return RuleOf(ParseSafetensors(Shard(entries), kConfig, hf));
  };
  // Scales without their weight are a tensor of their own.
  const auto orphan =
      ParseSafetensors(Shard({E("m.weight_scale", "F8_E4M3", {4, 4})}), kConfig, kNvfp4Hf);
  ASSERT_TRUE(orphan.has_value()) << orphan.error().ToString();
  EXPECT_EQ(Named(*orphan, "m.weight_scale").format.encoding, Encoding::kF8E4M3);
  EXPECT_EQ(Named(*orphan, "m.weight_scale").part, PartRole::kData);
  // Scales of the wrong shape, rows or dtype; a tensor scale of two values.
  EXPECT_EQ(rule({E("m.weight", "U8", {4, 32}), E("m.weight_scale", "F8_E4M3", {4, 5})}),
            Rule::kQuantization);
  EXPECT_EQ(rule({E("m.weight", "U8", {4, 32}), E("m.weight_scale", "F8_E4M3", {3, 4})}),
            Rule::kQuantization);
  EXPECT_EQ(rule({E("m.weight", "U8", {4, 32}), E("m.weight_scale", "F16", {4, 4})}),
            Rule::kQuantization);
  EXPECT_EQ(rule({E("m.weight", "BF16", {4, 64}), E("m.weight_scale", "F8_E4M3", {4, 4})}),
            Rule::kQuantization);
  EXPECT_EQ(rule({E("m.weight", "U8", {4, 32}), E("m.weight_scale", "F8_E4M3", {4, 4}),
                  E("m.weight_scale_2", "F32", {2})}),
            Rule::kQuantization);
  // Rows not whole blocks (K = 18), and three dimensions.
  EXPECT_EQ(rule({E("m.weight", "U8", {4, 9}), E("m.weight_scale", "F8_E4M3", {4, 1})}),
            Rule::kQuantization);
  EXPECT_EQ(rule({E("m.weight", "U8", {2, 4, 32}), E("m.weight_scale", "F8_E4M3", {2, 4, 4})}),
            Rule::kQuantization);
  // A scaled weight in an excluded module is described by its dtypes; one
  // whose dtypes match no convention cannot be.
  const auto excluded = ParseSafetensors(Shard(Nvfp4("lm_head", 4, 64)), kConfig, kNvfp4Hf);
  ASSERT_TRUE(excluded.has_value()) << excluded.error().ToString();
  EXPECT_EQ(Named(*excluded, "lm_head.weight").format.encoding, Encoding::kNvfp4);
  EXPECT_TRUE(Named(*excluded, "lm_head.weight").format.params.tensor_scale);
  EXPECT_EQ(rule({E("model.layers.3.mlp.gate.weight", "BF16", {4, 64}),
                  E("model.layers.3.mlp.gate.weight_scale", "F32", {4, 1})}),
            Rule::kQuantization);
  // MXFP8 with a tensor scale.
  const std::string mxfp8 = R"({"quantization":{"quant_algo":"MXFP8","group_size":32}})";
  auto with_s2 = Mxfp8("m", 4, 64);
  with_s2.push_back(E("m.weight_scale_2", "F32", {}));
  EXPECT_EQ(rule(with_s2, mxfp8), Rule::kQuantization);
  // Per module: a configured weight without scales is an unquantized
  // tensor; a pair matching no convention outside the configured modules,
  // and a configured pair of another scheme's dtypes, are refused.
  const std::string mixed =
      R"({"quant_method":"modelopt","quant_algo":"MIXED_PRECISION","quantized_layers":{"a":{"quant_algo":"NVFP4","group_size":16}}})";
  const auto plain = ParseSafetensors(
      Shard({E("a.weight", "BF16", {4, 64}), E("a.b.weight", "BF16", {4, 64})}), kConfig, mixed);
  ASSERT_TRUE(plain.has_value()) << plain.error().ToString();
  EXPECT_EQ(Named(*plain, "a.weight").format.encoding, Encoding::kBF16);
  EXPECT_EQ(Named(*plain, "a.b.weight").format.layout, Layout::kDense);
  EXPECT_EQ(rule(Mxfp8("a", 4, 64), mixed), Rule::kQuantization);
  EXPECT_EQ(rule({E("b.weight", "BF16", {4, 64}), E("b.weight_scale", "F32", {4, 1})}, mixed),
            Rule::kQuantization);
  EXPECT_EQ(rule({E("b.weight", "BF16", {4, 64})}, mixed), std::nullopt);
  // Exclusion patterns that backtrack on every scaled weight: matching
  // stops at the reader's budget rather than running for hours.
  std::string patterns;
  for (int i = 0; i < 256; ++i) {
    patterns += std::format(R"({}"*{}{}b")", i == 0 ? "" : ",", std::string(500, 'a'), i);
  }
  std::string literals;
  for (int i = 0; i < 3800; ++i) {
    literals += std::format(R"(,"model.layers.{}.mlp.gate")", i);
  }
  const std::string hostile = std::format(
      R"({{"quantization":{{"quant_algo":"NVFP4","group_size":16,"exclude_modules":[{}]}}}})",
      patterns);
  std::vector<Entry> pairs;
  for (int i = 0; i < 400; ++i) {
    for (Entry& e : Nvfp4(std::format("{}{}", std::string(480, 'a'), i), 1, 16, false, false)) {
      pairs.push_back(std::move(e));
    }
  }
  EXPECT_EQ(rule(pairs, hostile), Rule::kBounds);
  // Literal patterns are compared, not matched: thousands of them (as a
  // config listing every excluded module) stay within the budget.
  EXPECT_EQ(
      rule(pairs,
           std::format(
               R"({{"quantization":{{"quant_algo":"NVFP4","exclude_modules":["lm_head"{}]}}}})",
               literals)),
      std::nullopt);
  // A pattern longer than a key.
  EXPECT_EQ(
      rule(Nvfp4("m", 4, 64),
           std::format(R"({{"quantization":{{"quant_algo":"NVFP4","exclude_modules":["{}"]}}}})",
                       std::string(1025, 'x'))),
      Rule::kConfig);
}

TEST(ImportQuantizationTest, RecognizesAndRefusesMethods) {
  const auto shard = Shard({E("a.weight", "BF16", {4, 4})});
  const auto config_rule = [&](std::string_view qc) {
    return RuleOf(ParseSafetensors(
        shard, std::format(R"({{"model_type":"t","quantization_config":{}}})", qc)));
  };
  EXPECT_EQ(config_rule(R"({"quant_method":"compressed-tensors","format":"dense"})"), std::nullopt);
  for (
      const std::string_view qc : {
          R"({"quant_method":"compressed-tensors","format":"float-quantized"})",
          R"({"quant_method":"awq","bits":3,"group_size":128})",
          R"({"quant_method":"awq","bits":4,"group_size":256})",
          R"({"quant_method":"awq","bits":4,"group_size":128,"version":"marlin"})",
          R"({"quant_method":"awq","bits":4,"group_size":128,"zero_point":false})",
          R"({"quant_method":"gptq","bits":3,"group_size":128})",
          R"({"quant_method":"gptq","bits":4,"group_size":256})",
          R"({"quant_method":"bitsandbytes"})",
          R"({"quant_method":"modelopt","quant_algo":"MIXED_PRECISION","quantized_layers":{"a":{"quant_algo":"INT4_AWQ"}}})",
          R"({"group_size":64,"bits":4})",
      }) {
    EXPECT_EQ(config_rule(qc), Rule::kUnsupported) << qc;
  }
  for (
      const std::string_view qc : {
          R"({"quant_method":1})",
          R"({"quant_method":"modelopt"})",
          R"({"quant_method":"modelopt","quant_algo":"NVFP4","group_size":32})",
          R"({"quant_method":"modelopt","quant_algo":"MXFP8","group_size":16})",
          R"({"quant_method":"modelopt","quant_algo":"MIXED_PRECISION"})",
          R"({"quant_method":"modelopt","quant_algo":"MIXED_PRECISION","quantized_layers":{"a":{}}})",
          R"({"quant_method":"modelopt","quant_algo":"NVFP4","ignore":["a[0]"]})",
          R"({"quant_method":"modelopt","quant_algo":"NVFP4","ignore":"a"})",
          R"([])",
      }) {
    EXPECT_EQ(config_rule(qc), Rule::kConfig) << qc;
  }
  // MLX's own key, an object; a null one names nothing.
  EXPECT_EQ(RuleOf(ParseSafetensors(
                shard, R"({"model_type":"t","quantization":{"group_size":64,"bits":4}})")),
            Rule::kUnsupported);
  EXPECT_EQ(RuleOf(ParseSafetensors(shard, R"({"model_type":"t","quantization":null})")),
            std::nullopt);
  // config.json and hf_quant_config.json must agree.
  const std::string nvfp4 = R"({"quant_method":"modelopt","quant_algo":"NVFP4","group_size":16})";
  const std::string with = std::format(R"({{"model_type":"t","quantization_config":{}}})", nvfp4);
  EXPECT_TRUE(ParseSafetensors(shard, with, nvfp4).has_value());
  EXPECT_EQ(
      RuleOf(ParseSafetensors(
          shard, with, R"({"quant_method":"modelopt","quant_algo":"MXFP8","group_size":32})")),
      Rule::kConfig);
  EXPECT_EQ(RuleOf(ParseSafetensors(shard, with, "{")), Rule::kConfig);
}

TEST(ImportQuantizationTest, PairsModelOptNvfp4AndMxfp4Csf) {
  // NVFP4 with CSF encoding:
  // 16 rows, 64 cols (group 16 -> 4 scale columns).
  // Fixed scale tile = 16 base bytes + 16 * (4 / 2) = 48 bytes -> shape [16, 3] U8.
  // Exceptions shape [0] U32.
  const std::string nvfp4_csf_cfg =
      R"({"quant_method":"modelopt","quant_algo":"NVFP4","group_size":16,"weight_scale_encoding":"csf"})";
  const auto nvfp4_shard = Shard({
      E("m.weight", "U8", {16, 32}),
      E("m.weight_scale.nvfp4_csf_fixed", "U8", {16, 3}),
      E("m.weight_scale.nvfp4_csf_exceptions", "U32", {0}),
  });
  const auto nv_c = ParseSafetensors(
      nvfp4_shard, std::format(R"({{"model_type":"t","quantization_config":{}}})", nvfp4_csf_cfg));
  ASSERT_TRUE(nv_c.has_value()) << nv_c.error().ToString();
  const Tensor& nv_scale = Named(*nv_c, "m.weight_scale.nvfp4_csf_fixed");
  EXPECT_EQ(nv_scale.part, PartRole::kBlockScales);
  ASSERT_TRUE(nv_scale.csf.has_value());
  EXPECT_EQ(nv_scale.csf->codec, CsfCodec::kNvfp4Csf);
  EXPECT_TRUE(nv_scale.csf->exceptions.empty());
  EXPECT_EQ(nv_scale.format.shape.ne[0], 64U);
  EXPECT_EQ(nv_scale.format.shape.ne[1], 16U);

  // MXFP4 with CSF encoding:
  // 16 rows, 256 cols (group 32 -> 8 scale columns).
  // Fixed scale tile = 16 base bytes + 16 * (8 / 8) = 32 bytes -> shape [16, 2] U8.
  // Exceptions shape [1] U32.
  const std::string mxfp4_csf_cfg =
      R"({"quant_method":"modelopt","quant_algo":"MXFP4","group_size":32,"weight_scale_encoding":"csf"})";
  const auto mxfp4_shard = Shard({
      E("m.weight", "U8", {16, 128}),
      E("m.weight_scale.mxfp4_csf_fixed", "U8", {16, 2}),
      E("m.weight_scale.mxfp4_csf_exceptions", "U32", {1}),
  });
  const auto mx_c = ParseSafetensors(
      mxfp4_shard, std::format(R"({{"model_type":"t","quantization_config":{}}})", mxfp4_csf_cfg));
  ASSERT_TRUE(mx_c.has_value()) << mx_c.error().ToString();
  const Tensor& mx_scale = Named(*mx_c, "m.weight_scale.mxfp4_csf_fixed");
  EXPECT_EQ(mx_scale.part, PartRole::kBlockScales);
  ASSERT_TRUE(mx_scale.csf.has_value());
  EXPECT_EQ(mx_scale.csf->codec, CsfCodec::kMxfp4Csf);
  EXPECT_EQ(mx_scale.format.shape.ne[0], 256U);
  EXPECT_EQ(mx_scale.format.shape.ne[1], 16U);

  // Refusal: unknown weight_scale_encoding
  const std::string bad_encoding_cfg =
      R"({"quant_method":"modelopt","quant_algo":"NVFP4","group_size":16,"weight_scale_encoding":"unknown"})";
  EXPECT_EQ(RuleOf(ParseSafetensors(
                nvfp4_shard,
                std::format(R"({{"model_type":"t","quantization_config":{}}})", bad_encoding_cfg))),
            Rule::kUnsupported);

  // Refusal: missing exceptions tensor
  const auto missing_exc_shard = Shard({
      E("m.weight", "U8", {16, 32}),
      E("m.weight_scale.nvfp4_csf_fixed", "U8", {16, 3}),
  });
  EXPECT_EQ(RuleOf(ParseSafetensors(
                missing_exc_shard,
                std::format(R"({{"model_type":"t","quantization_config":{}}})", nvfp4_csf_cfg))),
            Rule::kQuantization);

  // Refusal: fixed dimensions mismatch (e.g. 64 bytes instead of 48)
  const auto bad_fixed_shard = Shard({
      E("m.weight", "U8", {16, 32}),
      E("m.weight_scale.nvfp4_csf_fixed", "U8", {16, 4}),
      E("m.weight_scale.nvfp4_csf_exceptions", "U32", {0}),
  });
  EXPECT_EQ(RuleOf(ParseSafetensors(
                bad_fixed_shard,
                std::format(R"({{"model_type":"t","quantization_config":{}}})", nvfp4_csf_cfg))),
            Rule::kQuantization);
}

// The model's activation dtype (config.json's `dtype` or `torch_dtype`, at the
// root or in `text_config`) marks its affine tensors for F16 tiles (F11-2a);
// the scales' F16 element alone does not.
TEST(ImportQuantizationTest, AffineTensorsOfAnF16ModelGetF16Activations) {
  const std::string awq =
      R"("quantization_config":{"quant_method":"awq","bits":4,"group_size":32,"zero_point":true,"version":"gemm"})";
  const auto shard = Shard({
      E("m.qweight", "I32", {64, 2}),
      E("m.scales", "F16", {2, 16}),
      E("m.qzeros", "I32", {2, 2}),
      E("m.norm", "F16", {16}),
  });
  for (const auto& [dtype, f16] : std::initializer_list<std::pair<std::string_view, bool>>{
           {"", false},
           {R"("torch_dtype":"float16",)", true},
           {R"("dtype":"float16",)", true},
           {R"("torch_dtype":"bfloat16",)", false},
           {R"("dtype":"bfloat16","torch_dtype":"float16",)", false},
           {R"("text_config":{"torch_dtype":"float16"},)", true},
           {R"("torch_dtype":"bfloat16","text_config":{"dtype":"float16"},)", false},
           {R"("torch_dtype":"float32",)", false},
       }) {
    SCOPED_TRACE(dtype);
    const auto c = ParseSafetensors(shard, std::format(R"({{"model_type":"t",{}{}}})", dtype, awq));
    ASSERT_TRUE(c.has_value()) << c.error().ToString();
    for (const char* name : {"m.weight", "m.weight_scale", "m.weight_zero"}) {
      EXPECT_EQ(Named(*c, name).format.params.f16_activations, f16) << name;
    }
    EXPECT_FALSE(Named(*c, "m.norm").format.params.f16_activations);
  }
}

TEST(ImportQuantizationTest, PairsAwqAndGptqAndCompressedTensors) {
  // 1. AWQ: bits 4, group 32, zero_point true, version "gemm"
  {
    const std::string awq_cfg =
        R"({"quant_method":"awq","bits":4,"group_size":32,"zero_point":true,"version":"gemm"})";
    const auto shard = Shard({
        E("m.qweight", "I32", {64, 2}),  // K = 64, N = 16 -> 512 bytes
        E("m.scales", "F16", {2, 16}),   // G = 2, N = 16 -> 64 bytes
        E("m.qzeros", "I32", {2, 2}),    // G = 2, N / 8 = 2 -> 16 bytes
    });
    const auto c = ParseSafetensors(
        shard, std::format(R"({{"model_type":"t","quantization_config":{}}})", awq_cfg));
    ASSERT_TRUE(c.has_value()) << c.error().ToString();

    const Tensor& w = Named(*c, "m.weight");
    EXPECT_EQ(w.format.encoding, Encoding::kAffine);
    EXPECT_EQ(w.format.params.bits, 4);
    EXPECT_EQ(w.format.params.group, 32);
    EXPECT_TRUE(w.format.params.zero_point);
    EXPECT_EQ(w.format.params.scale, format::AffineScale::kF16);
    EXPECT_EQ(w.part, PartRole::kCodes);
    EXPECT_EQ(w.dims, (std::vector<std::uint64_t>{16, 32}));
    EXPECT_EQ(w.dtype, "U8");
    ASSERT_TRUE(w.affine_pack.has_value());
    EXPECT_EQ(w.affine_pack->kind, AffinePackKind::kAwqCodes);
    EXPECT_EQ(w.affine_pack->k, 64U);
    EXPECT_EQ(w.affine_pack->n, 16U);
    EXPECT_EQ(w.affine_pack->group, 32U);
    EXPECT_EQ(w.affine_pack->bits, 4U);

    const Tensor& s = Named(*c, "m.weight_scale");
    EXPECT_EQ(s.part, PartRole::kBlockScales);
    EXPECT_EQ(s.dims, (std::vector<std::uint64_t>{16, 2}));
    EXPECT_EQ(s.dtype, "F16");
    ASSERT_TRUE(s.affine_pack.has_value());
    EXPECT_EQ(s.affine_pack->kind, AffinePackKind::kTransposeScales);

    const Tensor& z = Named(*c, "m.weight_zero");
    EXPECT_EQ(z.part, PartRole::kZeros);
    EXPECT_EQ(z.dims, (std::vector<std::uint64_t>{16, 1}));
    EXPECT_EQ(z.dtype, "U8");
    ASSERT_TRUE(z.affine_pack.has_value());
    EXPECT_EQ(z.affine_pack->kind, AffinePackKind::kAwqZeros);

    EXPECT_EQ(SourcePartBytes(w), 512U);
    EXPECT_EQ(SourcePartBytes(s), 64U);
    EXPECT_EQ(SourcePartBytes(z), 16U);

    // Refusals
    EXPECT_EQ(
        RuleOf(ParseSafetensors(
            shard,
            R"({"model_type":"t","quantization_config":{"quant_method":"awq","bits":8,"group_size":32}})")),
        Rule::kUnsupported);
    EXPECT_EQ(
        RuleOf(ParseSafetensors(
            shard,
            R"({"model_type":"t","quantization_config":{"quant_method":"awq","bits":4,"group_size":256}})")),
        Rule::kUnsupported);
    EXPECT_EQ(
        RuleOf(ParseSafetensors(
            shard,
            R"({"model_type":"t","quantization_config":{"quant_method":"awq","bits":4,"group_size":32,"zero_point":false}})")),
        Rule::kUnsupported);
    EXPECT_EQ(
        RuleOf(ParseSafetensors(
            shard,
            R"({"model_type":"t","quantization_config":{"quant_method":"awq","bits":4,"group_size":32,"version":"marlin"}})")),
        Rule::kUnsupported);
  }

  // 2. GPTQ: v1, v2, 8-bit, g_idx
  {
    // v1: 4-bit with g_idx
    const std::string gptq_v1_cfg =
        R"({"quant_method":"gptq","bits":4,"group_size":32,"desc_act":false})";
    auto shard_v1 = Shard({
        E("m.qweight", "I32", {8, 16}),  // K / 8 = 8, N = 16 -> 512 bytes
        E("m.scales", "F32", {2, 16}),   // G = 2, N = 16 -> 128 bytes
        E("m.qzeros", "I32", {2, 2}),    // G = 2, N / 8 = 2 -> 16 bytes
        E("m.g_idx", "I32", {64}),       // K = 64 -> 256 bytes
    });
    std::uint64_t hlen = 0;
    std::memcpy(&hlen, shard_v1.data(), 8);
    const std::size_t g_off = 8 + hlen + 656;
    for (std::uint64_t k = 0; k < 64; ++k) {
      std::int32_t val = static_cast<std::int32_t>(k / 32);
      std::memcpy(shard_v1.data() + g_off + k * sizeof(std::int32_t), &val, sizeof(std::int32_t));
    }
    const auto c_v1 = ParseSafetensors(
        shard_v1, std::format(R"({{"model_type":"t","quantization_config":{}}})", gptq_v1_cfg));
    ASSERT_TRUE(c_v1.has_value()) << c_v1.error().ToString();

    const Tensor& w = Named(*c_v1, "m.weight");
    EXPECT_EQ(w.format.encoding, Encoding::kAffine);
    EXPECT_EQ(w.format.params.bits, 4);
    EXPECT_EQ(w.format.params.group, 32);
    EXPECT_TRUE(w.format.params.zero_point);
    EXPECT_EQ(w.format.params.scale, format::AffineScale::kF32);
    ASSERT_TRUE(w.affine_pack.has_value());
    EXPECT_EQ(w.affine_pack->kind, AffinePackKind::kGptqCodes);
    EXPECT_TRUE(w.affine_pack->gptq_v1_offset);
    ASSERT_TRUE(w.affine_pack->g_idx_tensor_index.has_value());

    const Tensor& s = Named(*c_v1, "m.weight_scale");
    EXPECT_EQ(s.part, PartRole::kBlockScales);
    ASSERT_TRUE(s.affine_pack.has_value());
    EXPECT_EQ(s.affine_pack->kind, AffinePackKind::kTransposeScales);

    const Tensor& z = Named(*c_v1, "m.weight_zero");
    EXPECT_EQ(z.part, PartRole::kZeros);
    ASSERT_TRUE(z.affine_pack.has_value());
    EXPECT_EQ(z.affine_pack->kind, AffinePackKind::kGptqZeros);
    EXPECT_TRUE(z.affine_pack->gptq_v1_offset);

    EXPECT_EQ(SourcePartBytes(w), 512U);
    EXPECT_EQ(SourcePartBytes(s), 128U);
    EXPECT_EQ(SourcePartBytes(z), 16U);

    // v2: checkpoint_format "gptq_v2"
    const std::string gptq_v2_cfg =
        R"({"quant_method":"gptq","bits":4,"group_size":32,"checkpoint_format":"gptq_v2"})";
    const auto c_v2 = ParseSafetensors(
        shard_v1, std::format(R"({{"model_type":"t","quantization_config":{}}})", gptq_v2_cfg));
    ASSERT_TRUE(c_v2.has_value()) << c_v2.error().ToString();
    EXPECT_FALSE(Named(*c_v2, "m.weight").affine_pack->gptq_v1_offset);
    EXPECT_FALSE(Named(*c_v2, "m.weight_zero").affine_pack->gptq_v1_offset);

    // 8-bit GPTQ
    const std::string gptq_8b_cfg = R"({"quant_method":"gptq","bits":8,"group_size":32})";
    const auto shard_8b = Shard({
        E("m.qweight", "I32", {16, 16}),  // K / 4 = 16, N = 16 -> 1024 bytes
        E("m.scales", "F16", {2, 16}),    // G = 2, N = 16 -> 64 bytes
        E("m.qzeros", "I32", {2, 4}),     // G = 2, N / 4 = 4 -> 32 bytes
    });
    const auto c_8b = ParseSafetensors(
        shard_8b, std::format(R"({{"model_type":"t","quantization_config":{}}})", gptq_8b_cfg));
    ASSERT_TRUE(c_8b.has_value()) << c_8b.error().ToString();
    const Tensor& w8 = Named(*c_8b, "m.weight");
    EXPECT_EQ(w8.dims, (std::vector<std::uint64_t>{16, 64}));
    EXPECT_EQ(w8.format.params.bits, 8);
    const Tensor& z8 = Named(*c_8b, "m.weight_zero");
    EXPECT_EQ(z8.dims, (std::vector<std::uint64_t>{16, 2}));
    EXPECT_EQ(SourcePartBytes(w8), 1024U);
    EXPECT_EQ(SourcePartBytes(z8), 32U);

    // Refusals and desc_act: true static validation
    EXPECT_EQ(
        RuleOf(ParseSafetensors(
            shard_v1,
            R"({"model_type":"t","quantization_config":{"quant_method":"gptq","bits":4,"group_size":32,"desc_act":true}})")),
        std::nullopt);

    // A g_idx whose groups are not whole groups of the group size refuses
    // (Rule::kQuantization), with desc_act or without.
    auto bad_shard = shard_v1;
    std::int32_t bad_val = 1;
    std::memcpy(bad_shard.data() + g_off, &bad_val, sizeof(std::int32_t));
    for (const std::string_view desc_act : {"true", "false"}) {
      EXPECT_EQ(
          RuleOf(ParseSafetensors(
              bad_shard,
              std::format(
                  R"({{"model_type":"t","quantization_config":{{"quant_method":"gptq","bits":4,"group_size":32,"desc_act":{}}}}})",
                  desc_act))),
          Rule::kQuantization)
          << desc_act;
    }

    // desc_act: true with an act-order g_idx (whole groups in another
    // order): the weight's parts take format::Layout::kPermutedSplit, the
    // codes route stores K sorted stably by group, and the g_idx becomes the
    // kInputOrder part, routed from its own bytes.
    {
      auto act = shard_v1;
      // Code k of column n is (k + n) mod 16; g_idx[k] = k mod 2.
      const std::size_t q_off = 8 + hlen;
      for (std::uint64_t wi = 0; wi < 8; ++wi) {
        for (std::uint64_t n = 0; n < 16; ++n) {
          std::uint32_t word = 0;
          for (std::uint64_t j = 0; j < 8; ++j)
            word |= static_cast<std::uint32_t>(((8 * wi) + j + n) % 16) << (4 * j);
          std::memcpy(act.data() + q_off + ((wi * 16 + n) * 4), &word, 4);
        }
      }
      for (std::uint64_t k = 0; k < 64; ++k) {
        const auto val = static_cast<std::int32_t>(k % 2);
        std::memcpy(act.data() + g_off + k * sizeof(std::int32_t), &val, sizeof(std::int32_t));
      }
      const auto cp = ParseSafetensors(
          act,
          R"({"model_type":"t","quantization_config":{"quant_method":"gptq","bits":4,"group_size":32,"desc_act":true}})");
      ASSERT_TRUE(cp.has_value()) << cp.error().ToString();
      // The g_idx is authoritative (as GPTQModel and transformers apply it):
      // desc_act false with the same g_idx imports the same permuted weight.
      {
        const auto no_flag = ParseSafetensors(
            act,
            R"({"model_type":"t","quantization_config":{"quant_method":"gptq","bits":4,"group_size":32,"desc_act":false}})");
        ASSERT_TRUE(no_flag.has_value()) << no_flag.error().ToString();
        const Tensor& nw = Named(*no_flag, "m.weight");
        EXPECT_EQ(nw.format.layout, format::Layout::kPermutedSplit);
        ASSERT_NE(nw.affine_pack->input_order, nullptr);
        EXPECT_EQ(Named(*no_flag, "m.weight_input_order").part, PartRole::kInputOrder);
      }
      std::vector<std::uint32_t> want(64);
      for (std::uint32_t i = 0; i < 32; ++i) {
        want[i] = 2 * i;
        want[32 + i] = (2 * i) + 1;
      }
      const Tensor& pw = Named(*cp, "m.weight");
      ASSERT_TRUE(pw.affine_pack.has_value());
      EXPECT_EQ(pw.format.layout, format::Layout::kPermutedSplit);
      EXPECT_FALSE(pw.affine_pack->g_idx_tensor_index.has_value());
      ASSERT_NE(pw.affine_pack->input_order, nullptr);
      EXPECT_EQ(*pw.affine_pack->input_order, want);
      EXPECT_EQ(Named(*cp, "m.weight_scale").format, pw.format);
      EXPECT_EQ(Named(*cp, "m.weight_zero").format, pw.format);
      const Tensor& order = Named(*cp, "m.weight_input_order");
      EXPECT_EQ(order.part, PartRole::kInputOrder);
      EXPECT_EQ(order.format, pw.format);
      ASSERT_TRUE(order.affine_pack.has_value());
      EXPECT_EQ(order.affine_pack->kind, AffinePackKind::kInputOrder);
      EXPECT_EQ(SourcePartBytes(order), 256U);
      EXPECT_EQ(order.extent.bytes, 256U);

      const auto run =
          [](const AffinePackInfo& info,
             std::span<const std::byte> in) -> std::expected<std::vector<std::byte>, Error> {
        auto plan = PartRoutePlan::AffineUnpack(info);
        if (!plan) return std::unexpected(plan.error());
        std::vector<std::byte> ws(static_cast<std::size_t>(plan->workspace_bytes()));
        auto exec = plan->Start(ws);
        if (!exec) return std::unexpected(exec.error());
        std::vector<std::byte> out(static_cast<std::size_t>(plan->output_bytes()));
        auto ok = exec->Consume(
            0, in,
            [&](std::uint64_t at, std::span<const std::byte> b) -> std::expected<void, Error> {
              std::memcpy(out.data() + at, b.data(), b.size());
              return {};
            });
        if (!ok) return std::unexpected(ok.error());
        return out;
      };
      // Codes: stored code i of row n is the source's code want[i].
      const auto codes = run(*pw.affine_pack, std::span(act).subspan(q_off, 512));
      ASSERT_TRUE(codes.has_value()) << codes.error().ToString();
      ASSERT_EQ(codes->size(), 16U * 32);
      for (std::uint64_t n = 0; n < 16; ++n) {
        for (std::uint64_t i = 0; i < 64; ++i) {
          const auto byte = std::to_integer<std::uint32_t>((*codes)[(n * 32) + (i / 2)]);
          EXPECT_EQ((byte >> ((i % 2) * 4)) & 0xFU, (want[i] + n) % 16) << n << " " << i;
        }
      }
      // 8-bit codes: stored byte i of row n is the source's code want[i].
      {
        AffinePackInfo info8{.kind = AffinePackKind::kGptqCodes,
                             .k = 64,
                             .n = 4,
                             .group = 32,
                             .bits = 8,
                             .input_order = pw.affine_pack->input_order};
        std::vector<std::byte> in8(16U * 4 * 4);
        for (std::uint64_t wi = 0; wi < 16; ++wi)
          for (std::uint64_t n = 0; n < 4; ++n)
            for (std::uint64_t j = 0; j < 4; ++j)
              in8[((wi * 4 + n) * 4) + j] = static_cast<std::byte>((4 * wi) + j + (7 * n));
        const auto out8 = run(info8, in8);
        ASSERT_TRUE(out8.has_value()) << out8.error().ToString();
        for (std::uint64_t n = 0; n < 4; ++n)
          for (std::uint64_t i = 0; i < 64; ++i)
            EXPECT_EQ(std::to_integer<std::uint64_t>((*out8)[(n * 64) + i]), want[i] + (7 * n))
                << n << " " << i;
      }
      // The order, little-endian U32, from the g_idx bytes.
      const auto bytes = run(*order.affine_pack, std::span(act).subspan(g_off, 256));
      ASSERT_TRUE(bytes.has_value()) << bytes.error().ToString();
      ASSERT_EQ(bytes->size(), 256U);
      EXPECT_EQ(std::memcmp(bytes->data(), want.data(), 256), 0);
      // A g_idx that changed after the read is refused.
      auto changed = std::vector<std::byte>(act.begin() + static_cast<std::ptrdiff_t>(g_off),
                                            act.begin() + static_cast<std::ptrdiff_t>(g_off + 256));
      std::swap_ranges(changed.begin(), changed.begin() + 4, changed.begin() + 4);
      const auto stale = run(*order.affine_pack, changed);
      ASSERT_FALSE(stale.has_value());
      EXPECT_EQ(stale.error().rule, Rule::kIo);
      // An input order belongs to codes and g_idx routes only.
      AffinePackInfo zeros_with_order = *Named(*cp, "m.weight_zero").affine_pack;
      zeros_with_order.input_order = pw.affine_pack->input_order;
      EXPECT_FALSE(PartRoutePlan::AffineUnpack(zeros_with_order).has_value());
    }

    // desc_act: true requires g_idx companion
    EXPECT_EQ(
        RuleOf(ParseSafetensors(
            Shard({
                E("m.qweight", "I32", {8, 16}),
                E("m.scales", "F32", {2, 16}),
                E("m.qzeros", "I32", {2, 2}),
            }),
            R"({"model_type":"t","quantization_config":{"quant_method":"gptq","bits":4,"group_size":32,"desc_act":true}})")),
        Rule::kQuantization);

    EXPECT_EQ(RuleOf(ParseSafetensors(
                  Shard({E("m.qweight", "I32", {8, 16})}),
                  std::format(R"({{"model_type":"t","quantization_config":{}}})", gptq_v1_cfg))),
              Rule::kQuantization);
  }

  // 3. compressed-tensors: nvfp4-pack-quantized and pack-quantized
  {
    // nvfp4-pack-quantized
    const std::string nvfp4_cfg =
        R"({"quant_method":"compressed-tensors","format":"nvfp4-pack-quantized"})";
    const auto nvfp4_shard = Shard({
        E("m.weight_packed", "U8", {16, 32}),     // N = 16, K = 64
        E("m.weight_scale", "F8_E4M3", {16, 4}),  // N = 16, K / 16 = 4
        E("m.weight_global_scale", "F32", {1}),
    });
    const auto c_nv = ParseSafetensors(
        nvfp4_shard, std::format(R"({{"model_type":"t","quantization_config":{}}})", nvfp4_cfg));
    ASSERT_TRUE(c_nv.has_value()) << c_nv.error().ToString();

    const Tensor& w = Named(*c_nv, "m.weight");
    EXPECT_EQ(w.format.encoding, Encoding::kNvfp4);
    EXPECT_EQ(w.part, PartRole::kCodes);
    EXPECT_TRUE(w.format.params.tensor_scale);

    const Tensor& s = Named(*c_nv, "m.weight_scale");
    EXPECT_EQ(s.format.encoding, Encoding::kNvfp4);
    EXPECT_EQ(s.part, PartRole::kBlockScales);

    const Tensor& s2 = Named(*c_nv, "m.weight_scale_2");
    EXPECT_EQ(s2.format.encoding, Encoding::kNvfp4);
    EXPECT_EQ(s2.part, PartRole::kTensorScale);
    EXPECT_EQ(s2.scalar_storage, Encoding::kF32);
    EXPECT_EQ(s2.scalar_fold, ScalarFold::kReciprocal);
    EXPECT_EQ(SourcePartBytes(s2), 4U);

    // pack-quantized
    const std::string pack_cfg =
        R"({"quant_method":"compressed-tensors","format":"pack-quantized","config_groups":{"g":{"weights":{"num_bits":4,"group_size":32,"strategy":"group","symmetric":false}}}})";
    const auto pack_shard = Shard({
        E("m.weight_packed", "I32", {16, 8}),     // [N, K / 8] -> row packed
        E("m.weight_scale", "F16", {16, 2}),      // [N, G] -> already row major
        E("m.weight_zero_point", "I32", {2, 2}),  // [G, N / 8]
    });
    const auto c_pack = ParseSafetensors(
        pack_shard, std::format(R"({{"model_type":"t","quantization_config":{}}})", pack_cfg));
    ASSERT_TRUE(c_pack.has_value()) << c_pack.error().ToString();

    const Tensor& pw = Named(*c_pack, "m.weight");
    EXPECT_EQ(pw.format.encoding, Encoding::kAffine);
    ASSERT_TRUE(pw.affine_pack.has_value());
    EXPECT_EQ(pw.affine_pack->kind, AffinePackKind::kRowPackedCodes);

    const Tensor& ps = Named(*c_pack, "m.weight_scale");
    EXPECT_EQ(ps.format.encoding, Encoding::kAffine);
    EXPECT_FALSE(ps.affine_pack.has_value());  // row major, no transpose needed

    const Tensor& pz = Named(*c_pack, "m.weight_zero");
    EXPECT_EQ(pz.format.encoding, Encoding::kAffine);
    ASSERT_TRUE(pz.affine_pack.has_value());
    EXPECT_EQ(pz.affine_pack->kind, AffinePackKind::kGptqZeros);
    EXPECT_FALSE(pz.affine_pack->gptq_v1_offset);
  }

  // 4. compressed-tensors: symmetric pack-quantized with companion .weight_shape
  {
    const std::string pack_cfg =
        R"({"quant_method":"compressed-tensors","format":"pack-quantized","config_groups":{"g":{"weights":{"num_bits":4,"group_size":32,"strategy":"group","symmetric":true}}}})";

    // N <= G (e.g. N = 2, G = 2, group_size = 32, num_bits = 4, pack = 8, K = 64)
    // Row packed codes: weight_packed is [N, K / pack] = [2, 8]
    // weight_scale is [N, G] = [2, 2]
    // weight_shape is [2] (holds [N, K] = [2, 64])
    const auto row_shard = Shard({
        E("m.weight_packed", "I32", {2, 8}),
        E("m.weight_scale", "F16", {2, 2}),
        E("m.weight_shape", "I64", {2}),
    });
    const auto c_row = ParseSafetensors(
        row_shard, std::format(R"({{"model_type":"t","quantization_config":{}}})", pack_cfg));
    ASSERT_TRUE(c_row.has_value()) << c_row.error().ToString();

    const Tensor& pw = Named(*c_row, "m.weight");
    EXPECT_EQ(pw.format.encoding, Encoding::kAffine);
    ASSERT_TRUE(pw.affine_pack.has_value());
    EXPECT_EQ(pw.affine_pack->kind, AffinePackKind::kRowPackedCodes);
    EXPECT_EQ(pw.affine_pack->n, 2U);
    EXPECT_EQ(pw.affine_pack->k, 64U);

    const Tensor& ps = Named(*c_row, "m.weight_scale");
    EXPECT_EQ(ps.format.encoding, Encoding::kAffine);
    EXPECT_FALSE(ps.affine_pack.has_value());

    // Symmetric midpoint zeros are encoded via EncodingParams::symmetric without
    // synthesizing a physical zero-point tensor.
    EXPECT_TRUE(pw.format.params.symmetric);
    EXPECT_EQ(std::ranges::find_if(c_row->tensors,
                                   [](const Tensor& t) { return t.name == "m.weight_zero"; }),
              c_row->tensors.end());

    // Column packed codes (kGptqCodes): weight_packed is [K / pack, N] = [8, 2]
    // weight_scale is [G, N] = [2, 2]
    const auto col_shard = Shard({
        E("m.weight_packed", "I32", {8, 2}),
        E("m.weight_scale", "F16", {2, 2}),
        E("m.weight_shape", "I64", {2}),
    });
    const auto c_col = ParseSafetensors(
        col_shard, std::format(R"({{"model_type":"t","quantization_config":{}}})", pack_cfg));
    ASSERT_TRUE(c_col.has_value()) << c_col.error().ToString();

    const Tensor& cw = Named(*c_col, "m.weight");
    ASSERT_TRUE(cw.affine_pack.has_value());
    EXPECT_EQ(cw.affine_pack->kind, AffinePackKind::kGptqCodes);
    EXPECT_EQ(cw.affine_pack->n, 2U);
    EXPECT_EQ(cw.affine_pack->k, 64U);

    const Tensor& cs = Named(*c_col, "m.weight_scale");
    ASSERT_TRUE(cs.affine_pack.has_value());
    EXPECT_EQ(cs.affine_pack->kind, AffinePackKind::kTransposeScales);

    // N > G (e.g. N = 16, G = 2, group_size = 32, num_bits = 4, pack = 8, K = 64)
    const auto shard_large = Shard({
        E("m.weight_packed", "I32", {16, 8}),
        E("m.weight_scale", "F16", {16, 2}),
        E("m.weight_shape", "I64", {2}),
    });
    const auto c_large = ParseSafetensors(
        shard_large, std::format(R"({{"model_type":"t","quantization_config":{}}})", pack_cfg));
    ASSERT_TRUE(c_large.has_value()) << c_large.error().ToString();

    const Tensor& lw = Named(*c_large, "m.weight");
    ASSERT_TRUE(lw.affine_pack.has_value());
    EXPECT_EQ(lw.affine_pack->kind, AffinePackKind::kRowPackedCodes);
    EXPECT_EQ(lw.affine_pack->n, 16U);
    EXPECT_EQ(lw.affine_pack->k, 64U);

    EXPECT_TRUE(lw.format.params.symmetric);
    EXPECT_EQ(std::ranges::find_if(c_large->tensors,
                                   [](const Tensor& t) { return t.name == "m.weight_zero"; }),
              c_large->tensors.end());
  }
}

// ---------------------------------------------------------------- directories

using ImportSafetensorsFilesTest = ScratchTest;

TEST_F(ImportSafetensorsFilesTest, ReadsModelOptMxfp4PartsWithoutChangingTheirBytes) {
  const std::string config =
      R"({"model_type":"test","quantization_config":{"quant_method":"modelopt","quant_algo":"MXFP4","group_size":32}})";
  const auto source = Shard(Join({Mxfp4("m", 4, 64), {E("m.input_scale", "F32", {1})}}));
  Write(dir_ / "config.json", config);
  Write(dir_ / "model.safetensors", source);
  const auto checkpoint = ReadSafetensors(dir_);
  ASSERT_TRUE(checkpoint) << checkpoint.error().ToString();
  for (const std::string_view name : {"m.weight", "m.weight_scale"}) {
    const Tensor& tensor = Named(*checkpoint, name);
    ASSERT_EQ(checkpoint->files[tensor.extent.file].name, "model.safetensors");
    std::vector<std::byte> actual(tensor.extent.bytes);
    ASSERT_TRUE(checkpoint->Read(tensor.extent, 0, actual).has_value());
    EXPECT_TRUE(std::equal(actual.begin(), actual.end(),
                           source.begin() + static_cast<std::ptrdiff_t>(tensor.extent.offset)))
        << name;
  }
}

TEST_F(ImportSafetensorsFilesTest, ReadsShardedAndSingleCheckpoints) {
  Write(dir_ / "config.json", kConfig);
  const auto a = Shard({E("a", "F32", {2}), E("b", "F16", {3})});
  const auto b = Shard({E("c", "BF16", {4})});
  Write(dir_ / "model-00002.safetensors", b);
  Write(dir_ / "model-00001.safetensors", a);
  Write(dir_ / "model.safetensors.index.json", Index({{"a", "model-00001.safetensors"},
                                                      {"b", "model-00001.safetensors"},
                                                      {"c", "model-00002.safetensors"}}));
  Write(dir_ / "amax.safetensors", std::string_view("not read"));
  const auto c = ReadCheckpoint(dir_);
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  EXPECT_EQ(c->architecture, "test");
  ASSERT_EQ(c->files.size(), 4U);  // two shards, config.json, the index
  EXPECT_EQ(c->files[0].name, "model-00001.safetensors");
  EXPECT_EQ(c->files[1].name, "model-00002.safetensors");
  EXPECT_EQ(c->files[2].name, "config.json");
  EXPECT_EQ(c->files[3].name, "model.safetensors.index.json");
  ASSERT_EQ(c->tensors.size(), 3U);
  EXPECT_EQ(c->tensors[2].name, "c");
  EXPECT_EQ(c->tensors[2].extent.file, 1U);
  std::vector<std::byte> bytes(c->tensors[2].extent.bytes);
  ASSERT_TRUE(c->Read(c->tensors[2].extent, 0, bytes).has_value());
  EXPECT_TRUE(std::equal(bytes.begin(), bytes.end(),
                         b.begin() + static_cast<std::ptrdiff_t>(c->tensors[2].extent.offset)));

  // Both an index and model.safetensors, which the index does not name;
  // and an index that names it as a shard.
  Write(dir_ / "model.safetensors", a);
  EXPECT_EQ(RuleOf(ReadSafetensors(dir_)), Rule::kShards);
  Write(dir_ / "model.safetensors.index.json", Index({{"a", "model.safetensors"},
                                                      {"b", "model.safetensors"},
                                                      {"c", "model-00002.safetensors"}}));
  const auto named = ReadSafetensors(dir_);
  ASSERT_TRUE(named.has_value()) << named.error().ToString();
  ASSERT_EQ(named->files.size(), 4U);
  EXPECT_EQ(named->files[1].name, "model.safetensors");
  EXPECT_EQ(named->tensors.size(), 3U);
  // model.safetensors alone.
  std::filesystem::remove(dir_ / "model.safetensors.index.json");
  const auto single = ReadSafetensors(dir_);
  ASSERT_TRUE(single.has_value()) << single.error().ToString();
  EXPECT_EQ(single->files[0].name, "model.safetensors");
  EXPECT_EQ(single->tensors.size(), 2U);
  // Neither.
  std::filesystem::remove(dir_ / "model.safetensors");
  EXPECT_EQ(RuleOf(ReadSafetensors(dir_)), Rule::kFileType);
  // No config.json.
  Write(dir_ / "model.safetensors", a);
  std::filesystem::remove(dir_ / "config.json");
  EXPECT_EQ(RuleOf(ReadSafetensors(dir_)), Rule::kConfig);
}

TEST_F(ImportSafetensorsFilesTest, ReadsShardsWithRelativeTensorsPrefix) {
  Write(dir_ / "config.json", kConfig);
  const auto a = Shard({E("a", "F32", {2}), E("b", "F16", {3})});
  const auto b = Shard({E("c", "BF16", {4})});
  Write(dir_ / "tensors" / "model-00001.safetensors", a);
  Write(dir_ / "tensors" / "model-00002.safetensors", b);
  Write(dir_ / "model.safetensors.index.json", Index({{"a", "tensors/model-00001.safetensors"},
                                                      {"b", "tensors/model-00001.safetensors"},
                                                      {"c", "tensors/model-00002.safetensors"}}));
  const auto c = ReadCheckpoint(dir_);
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  EXPECT_EQ(c->architecture, "test");
  ASSERT_EQ(c->files.size(), 4U);
  EXPECT_EQ(c->files[0].name, "tensors/model-00001.safetensors");
  EXPECT_EQ(c->files[1].name, "tensors/model-00002.safetensors");
  EXPECT_EQ(c->files[2].name, "config.json");
  EXPECT_EQ(c->files[3].name, "model.safetensors.index.json");
  ASSERT_EQ(c->tensors.size(), 3U);
  EXPECT_EQ(c->tensors[0].name, "a");
  EXPECT_EQ(c->tensors[2].name, "c");
  EXPECT_EQ(c->tensors[2].extent.file, 1U);

  // Refusal: directory traversal or invalid shard path under tensors/
  Write(dir_ / "model.safetensors.index.json",
        Index({{"a", "tensors/../model-00001.safetensors"}}));
  EXPECT_EQ(RuleOf(ReadSafetensors(dir_)), Rule::kConfig);
  Write(dir_ / "model.safetensors.index.json", Index({{"a", "other/model-00001.safetensors"}}));
  EXPECT_EQ(RuleOf(ReadSafetensors(dir_)), Rule::kConfig);
}

TEST_F(ImportSafetensorsFilesTest, RefusesIndexesThatDisagree) {
  Write(dir_ / "config.json", kConfig);
  Write(dir_ / "s1.safetensors", Shard({E("a", "F32", {2}), E("b", "F16", {3})}));
  Write(dir_ / "s2.safetensors", Shard({E("c", "BF16", {4})}));
  const auto with = [&](const std::string& index) {
    Write(dir_ / "model.safetensors.index.json", index);
    return RuleOf(ReadSafetensors(dir_));
  };
  EXPECT_EQ(
      with(Index({{"a", "s1.safetensors"}, {"b", "s1.safetensors"}, {"c", "s2.safetensors"}})),
      std::nullopt);
  // A shard holding a tensor the index leaves out or places elsewhere.
  EXPECT_EQ(with(Index({{"a", "s1.safetensors"}, {"c", "s2.safetensors"}})), Rule::kShards);
  EXPECT_EQ(
      with(Index({{"a", "s1.safetensors"}, {"b", "s2.safetensors"}, {"c", "s2.safetensors"}})),
      Rule::kShards);
  // A tensor no shard holds; a shard that does not exist.
  EXPECT_EQ(with(Index({{"a", "s1.safetensors"},
                        {"b", "s1.safetensors"},
                        {"c", "s2.safetensors"},
                        {"d", "s2.safetensors"}})),
            Rule::kShards);
  EXPECT_EQ(with(Index({{"a", "s1.safetensors"},
                        {"b", "s1.safetensors"},
                        {"c", "s2.safetensors"},
                        {"d", "s3.safetensors"}})),
            Rule::kFileType);
  // Shard names that are not plain .safetensors file names.
  for (const std::string_view shard :
       {"../s1.safetensors", "sub/s1.safetensors", "..", "s1.bin", ".safetensors"}) {
    EXPECT_EQ(with(Index({{"a", std::string(shard)}})),
              shard == ".safetensors" ? Rule::kFileType : Rule::kConfig)
        << shard;
  }
  // Members other than weight_map are not read; not JSON, no weight_map.
  EXPECT_EQ(with(Index({{"a", "s1.safetensors"}, {"b", "s1.safetensors"}, {"c", "s2.safetensors"}},
                       R"(,"other":{"x":[1]})")),
            std::nullopt);
  EXPECT_EQ(
      with(
          R"({"metadata":1,"weight_map":{"a":"s1.safetensors","b":"s1.safetensors","c":"s2.safetensors"}})"),
      std::nullopt);
  EXPECT_EQ(with(R"({"metadata":{}})"), Rule::kConfig);
  EXPECT_EQ(with("{"), Rule::kConfig);
  EXPECT_EQ(with(R"({"weight_map":[]})"), Rule::kConfig);
}

TEST_F(ImportSafetensorsFilesTest, SkippedNamesStayValidWhileLaterShardsGrowTheInventory) {
  Write(dir_ / "config.json", kConfig);
  std::map<std::string, std::string> index;
  for (int i = 0; i < 32; ++i) {
    const auto shard = std::format("s{:02}.safetensors", i);
    const auto a = std::format("a{:02}", i), b = std::format("b{:02}", i);
    index.emplace(a, shard);
    index.emplace(b, shard);
    Write(dir_ / shard, Shard({E(a, "F32", {0}), E(b, "F16", {0})}));
  }
  Write(dir_ / "model.safetensors.index.json", Index(index));
  const auto checkpoint = ReadSafetensors(dir_);
  ASSERT_TRUE(checkpoint) << checkpoint.error().ToString();
  EXPECT_TRUE(checkpoint->tensors.empty());
  ASSERT_EQ(checkpoint->skipped_tensors.size(), 64U);
  for (std::size_t i = 0; i < checkpoint->skipped_tensors.size(); ++i) {
    EXPECT_EQ(checkpoint->skipped_tensors[i].file, i / 2);
    EXPECT_EQ(checkpoint->skipped_tensors[i].name,
              std::format("{}{:02}", i % 2 == 0 ? 'a' : 'b', i / 2));
  }
}

TEST_F(ImportSafetensorsFilesTest, AggregateTensorCapIncludesAnEntireEmptyInventory) {
  Write(dir_ / "config.json", kConfig);
  // The index establishes the aggregate bound before any shard is allocated,
  // including when all of its tensors would have zero elements.
  std::string index = R"({"weight_map":{)";
  for (std::size_t i = 0; i <= kMaxTensors; ++i) {
    if (i) index += ',';
    index += std::format(R"("t{}":"s{}.safetensors")", i, i % 2);
  }
  index += "}}";
  Write(dir_ / "model.safetensors.index.json", index);
  EXPECT_EQ(RuleOf(ReadSafetensors(dir_)), Rule::kBounds);
}

TEST_F(ImportSafetensorsFilesTest, OpensDirectoriesThroughLinks) {
  Write(dir_ / "ckpt" / "config.json", kConfig);
  Write(dir_ / "blobs" / "weights", Shard({E("a", "F32", {2})}));
  std::filesystem::create_symlink("../blobs/weights", dir_ / "ckpt" / "model.safetensors");
  ASSERT_TRUE(ReadSafetensors(dir_ / "ckpt").has_value());
  // Modes others could use are no concern of the reader's.
  ::chmod((dir_ / "ckpt").c_str(), 0777);
  ::chmod((dir_ / "blobs" / "weights").c_str(), 0666);
  ASSERT_TRUE(ReadSafetensors(dir_ / "ckpt").has_value());
  ::chmod((dir_ / "ckpt").c_str(), 0755);
  ::chmod((dir_ / "blobs" / "weights").c_str(), 0644);
  // The checkpoint itself through a link.
  std::filesystem::create_directory_symlink(dir_ / "ckpt", dir_ / "alias");
  const auto c = ReadSafetensors(dir_ / "alias");
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  EXPECT_EQ(c->files[0].path, std::filesystem::canonical(dir_ / "ckpt") / "model.safetensors");
  EXPECT_EQ(RuleOf(ReadSafetensors(dir_ / "ckpt" / "config.json")), Rule::kFileType);
  EXPECT_EQ(RuleOf(ReadSafetensors(dir_ / "absent")), Rule::kFileType);
  // An optional document linking to nothing (a blob a cache never
  // fetched) is a broken checkpoint, not one without that document.
  std::filesystem::create_symlink("../blobs/never-fetched", dir_ / "ckpt" / "hf_quant_config.json");
  EXPECT_EQ(RuleOf(ReadSafetensors(dir_ / "ckpt")), Rule::kFileType);
}

TEST_F(ImportSafetensorsFilesTest, GptqStaticGidxValidationAndRefusal) {
  constexpr NormalizationLimits kFunded{std::uint64_t{2} << 30U, std::uint64_t{1} << 45U};
  const std::string config = R"({
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 16,
    "max_position_embeddings": 128,
    "rms_norm_eps": 0.000001,
    "rope_theta": 10000,
    "hidden_act": "silu",
    "vocab_size": 10,
    "tie_word_embeddings": false,
    "quantization_config": {
      "quant_method": "gptq",
      "bits": 4,
      "group_size": 32,
      "desc_act": false
    }
  })";

  std::vector<Entry> entries{
      E("model.embed_tokens.weight", "F16", {10, 32}),
      E("model.norm.weight", "F16", {32}),
      E("lm_head.weight", "F16", {10, 32}),
      E("model.layers.0.input_layernorm.weight", "F16", {32}),
      E("model.layers.0.post_attention_layernorm.weight", "F16", {32}),
      E("model.layers.0.self_attn.q_proj.qweight", "I32", {4, 32}),
      E("model.layers.0.self_attn.q_proj.scales", "F16", {1, 32}),
      E("model.layers.0.self_attn.q_proj.qzeros", "I32", {1, 4}),
      E("model.layers.0.self_attn.q_proj.g_idx", "I32", {32}),
      E("model.layers.0.self_attn.k_proj.weight", "F16", {16, 32}),
      E("model.layers.0.self_attn.v_proj.weight", "F16", {16, 32}),
      E("model.layers.0.self_attn.o_proj.weight", "F16", {32, 32}),
      E("model.layers.0.mlp.gate_proj.weight", "F16", {64, 32}),
      E("model.layers.0.mlp.up_proj.weight", "F16", {64, 32}),
      // Act-order (K 64, two groups): format::Layout::kPermutedSplit.
      E("model.layers.0.mlp.down_proj.qweight", "I32", {8, 32}),
      E("model.layers.0.mlp.down_proj.scales", "F16", {2, 32}),
      E("model.layers.0.mlp.down_proj.qzeros", "I32", {2, 4}),
      E("model.layers.0.mlp.down_proj.g_idx", "I32", {64}),
  };

  auto shard_bytes = Shard(entries);
  std::uint64_t header_len = 0;
  std::memcpy(&header_len, shard_bytes.data(), 8);
  const std::size_t g_offset = 8 + header_len + 2064;
  std::vector<std::int32_t> static_g(32, 0);
  std::memcpy(shard_bytes.data() + g_offset, static_g.data(), 32 * sizeof(std::int32_t));
  // Every tensor before down_proj's g_idx: 15,664 bytes.
  const std::size_t down_g_offset = 8 + header_len + 15664;
  std::vector<std::int32_t> act_g(64);
  for (std::size_t k = 0; k < 64; ++k) act_g[k] = static_cast<std::int32_t>(k % 2);
  std::memcpy(shard_bytes.data() + down_g_offset, act_g.data(), 64 * sizeof(std::int32_t));

  Write(dir_ / "config.json", config);
  Write(dir_ / "model.safetensors", shard_bytes);

  // 1. Static group order: g_idx[k] = k / 32 = 0 (q_proj, kSplit), and an
  // act-order down_proj, whose input order normalizes as its fourth part.
  {
    auto cp = ReadSafetensors(dir_);
    ASSERT_TRUE(cp.has_value()) << cp.error().ToString();
    const Tensor& q = Named(*cp, "model.layers.0.self_attn.q_proj.weight");
    EXPECT_EQ(q.format.layout, Layout::kSplit);
    const Tensor& order = Named(*cp, "model.layers.0.mlp.down_proj.weight_input_order");
    EXPECT_EQ(order.format.layout, Layout::kPermutedSplit);
    auto plan = Normalize(std::move(*cp), kFunded);
    ASSERT_TRUE(plan.has_value()) << plan.error().ToString();
  }

  // 2. Non-static order: g_idx[0] = 1 != 0
  {
    int fd = ::open((dir_ / "model.safetensors").c_str(), O_WRONLY);
    ASSERT_GE(fd, 0);
    std::vector<std::int32_t> bad_g(32, 0);
    bad_g[0] = 1;
    ASSERT_EQ(::pwrite(fd, bad_g.data(), 32 * sizeof(std::int32_t), static_cast<off_t>(g_offset)),
              static_cast<ssize_t>(32 * sizeof(std::int32_t)));
    ::close(fd);

    auto cp = ReadSafetensors(dir_);
    ASSERT_FALSE(cp.has_value());
    EXPECT_EQ(cp.error().rule, Rule::kQuantization);
    EXPECT_TRUE(cp.error().reason.contains("GPTQ g_idx is neither static group order"))
        << cp.error().reason;
  }
}

TEST_F(ImportSafetensorsFilesTest, NormalizesCompressedTensorsSymmetricPackQuantized) {
  constexpr NormalizationLimits kFunded{std::uint64_t{2} << 30U, std::uint64_t{1} << 45U};
  const std::string config = R"({
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 16,
    "max_position_embeddings": 128,
    "rms_norm_eps": 0.000001,
    "rope_theta": 10000,
    "hidden_act": "silu",
    "vocab_size": 10,
    "tie_word_embeddings": false,
    "quantization_config": {
      "quant_method": "compressed-tensors",
      "format": "pack-quantized",
      "config_groups": {
        "group_0": {
          "weights": {
            "num_bits": 4,
            "group_size": 32,
            "strategy": "group",
            "symmetric": true
          }
        }
      }
    }
  })";

  std::vector<Entry> entries{
      E("model.embed_tokens.weight", "F16", {10, 32}),
      E("model.norm.weight", "F16", {32}),
      E("lm_head.weight", "F16", {10, 32}),
      E("model.layers.0.input_layernorm.weight", "F16", {32}),
      E("model.layers.0.post_attention_layernorm.weight", "F16", {32}),
      E("model.layers.0.self_attn.q_proj.weight_packed", "I32", {32, 4}),
      E("model.layers.0.self_attn.q_proj.weight_scale", "F16", {32, 1}),
      E("model.layers.0.self_attn.q_proj.weight_shape", "I64", {2}),
      E("model.layers.0.self_attn.k_proj.weight", "F16", {16, 32}),
      E("model.layers.0.self_attn.v_proj.weight", "F16", {16, 32}),
      E("model.layers.0.self_attn.o_proj.weight", "F16", {32, 32}),
      E("model.layers.0.mlp.gate_proj.weight", "F16", {64, 32}),
      E("model.layers.0.mlp.up_proj.weight", "F16", {64, 32}),
      E("model.layers.0.mlp.down_proj.weight", "F16", {32, 64}),
  };

  // weight_shape states the weight's [N, K] (checked by normalization).
  std::vector<std::byte> shard = Shard(entries);
  std::uint64_t data = 0, at = 0;
  for (const Entry& e : entries) {
    if (e.name.ends_with(".weight_shape")) at = data;
    data += e.bytes;
  }
  for (std::size_t i = 0; i < 2; ++i) {
    std::ranges::copy(
        Le(32, 8), shard.begin() + static_cast<std::ptrdiff_t>(shard.size() - data + at + (i * 8)));
  }
  Write(dir_ / "config.json", config);
  Write(dir_ / "model.safetensors", shard);

  auto cp = ReadSafetensors(dir_);
  ASSERT_TRUE(cp.has_value()) << cp.error().ToString();
  auto plan = Normalize(std::move(*cp), kFunded);
  ASSERT_TRUE(plan.has_value()) << plan.error().ToString();
}

// ---------------------------------------------------------------- pytorch_zip

namespace {

struct ZipEntry {
  std::string name;
  std::vector<std::byte> data;
  std::uint16_t compression_method = 0;
};

std::vector<std::byte> MakeSyntheticZip(const std::vector<ZipEntry>& entries) {
  std::vector<std::byte> out;
  struct CdEntry {
    std::string name;
    std::uint16_t comp_method;
    std::uint32_t size;
    std::uint32_t offset;
  };
  std::vector<CdEntry> cd;
  for (const auto& e : entries) {
    const auto offset = static_cast<std::uint32_t>(out.size());
    // Local header: PK\x03\x04
    AppendText(out, "\x50\x4b\x03\x04");
    Append(out, 20, 2);  // version
    Append(out, 0, 2);   // flags
    Append(out, e.compression_method, 2);
    Append(out, 0, 4);              // time, date
    Append(out, 0, 4);              // crc32
    Append(out, e.data.size(), 4);  // comp_size
    Append(out, e.data.size(), 4);  // uncomp_size
    Append(out, e.name.size(), 2);
    Append(out, 0, 2);  // extra_len
    AppendText(out, e.name);
    out.insert(out.end(), e.data.begin(), e.data.end());
    cd.push_back({e.name, e.compression_method, static_cast<std::uint32_t>(e.data.size()), offset});
  }

  const auto cd_offset = static_cast<std::uint32_t>(out.size());
  for (const auto& c : cd) {
    // PK\x01\x02
    AppendText(out, "\x50\x4b\x01\x02");
    Append(out, 20, 2);  // version made by
    Append(out, 20, 2);  // version needed
    Append(out, 0, 2);   // flags
    Append(out, c.comp_method, 2);
    Append(out, 0, 4);  // time, date
    Append(out, 0, 4);  // crc32
    Append(out, c.size, 4);
    Append(out, c.size, 4);
    Append(out, c.name.size(), 2);
    Append(out, 0, 2);  // extra_len
    Append(out, 0, 2);  // comment_len
    Append(out, 0, 2);  // disk
    Append(out, 0, 2);  // internal attr
    Append(out, 0, 4);  // external attr
    Append(out, c.offset, 4);
    AppendText(out, c.name);
  }
  const auto cd_size = static_cast<std::uint32_t>(out.size() - cd_offset);

  // EOCD: PK\x05\x06
  AppendText(out, "\x50\x4b\x05\x06");
  Append(out, 0, 2);          // disk
  Append(out, 0, 2);          // disk start
  Append(out, cd.size(), 2);  // entries on disk
  Append(out, cd.size(), 2);  // total entries
  Append(out, cd_size, 4);
  Append(out, cd_offset, 4);
  Append(out, 0, 2);  // comment len

  return out;
}

std::vector<std::byte> MakeSyntheticPickle(std::string_view name,
                                           const std::vector<std::uint64_t>& shape,
                                           std::string_view storage_key, std::uint64_t numel,
                                           std::string_view storage = "FloatStorage") {
  std::vector<std::byte> p;
  AppendText(p, "\x80\x02");
  AppendText(p, "ccollections\nOrderedDict\n");
  AppendText(p, ")");
  AppendText(p, "R");
  AppendText(p, "(");
  AppendText(p, "X");
  Append(p, name.size(), 4);
  AppendText(p, name);

  AppendText(p, "ctorch._utils\n_rebuild_tensor_v2\n");
  AppendText(p, "(");

  // Storage persistent id: tuple of 5 items, followed by 'Q' (BINPERSID)
  AppendText(p, "(");
  AppendText(p, "X");
  Append(p, 7, 4);
  AppendText(p, "storage");
  AppendText(p, std::string("ctorch\n") + std::string(storage) + "\n");
  AppendText(p, "X");
  Append(p, storage_key.size(), 4);
  AppendText(p, storage_key);
  AppendText(p, "X");
  Append(p, 3, 4);
  AppendText(p, "cpu");
  AppendText(p, "J");
  Append(p, numel, 4);
  AppendText(p, "t");
  AppendText(p, "Q");

  // offset: K (BININT1) followed by 1-byte value 0
  AppendText(p, "K");
  Append(p, 0, 1);

  // size tuple
  AppendText(p, "(");
  for (auto s : shape) {
    AppendText(p, "J");
    Append(p, s, 4);
  }
  AppendText(p, "t");

  // stride tuple
  AppendText(p, "(");
  std::uint64_t stride = 1;
  std::vector<std::uint64_t> strides(shape.size());
  for (std::size_t d = shape.size(); d-- > 0;) {
    strides[d] = stride;
    stride *= shape[d];
  }
  for (auto st : strides) {
    AppendText(p, "J");
    Append(p, st, 4);
  }
  AppendText(p, "t");

  // requires_grad
  AppendText(p, "\x89");
  // backward_hooks
  AppendText(p, "ccollections\nOrderedDict\n)R");
  AppendText(p, "t");
  AppendText(p, "R");

  AppendText(p, "u");
  AppendText(p, ".");
  return p;
}

}  // namespace

TEST(PytorchZipTest, ParsesSyntheticTensorAndScalar) {
  // 1. 2D Tensor
  {
    const auto pkl = MakeSyntheticPickle("model.dense.weight", {2, 3}, "0", 6);
    std::vector<std::byte> data(6 * 4, std::byte{0x42});
    const auto zip = MakeSyntheticZip({
        {"archive/data.pkl", pkl},
        {"archive/data/0", data},
    });

    const auto ckpt = ParsePytorchZip(zip);
    ASSERT_TRUE(ckpt.has_value()) << ckpt.error().ToString();
    EXPECT_EQ(ckpt->container, "pytorch_zip");
    ASSERT_EQ(ckpt->tensors.size(), 1U);
    EXPECT_EQ(ckpt->tensors[0].name, "model.dense.weight");
    EXPECT_EQ(ckpt->tensors[0].dims, (std::vector<std::uint64_t>{2, 3}));
    EXPECT_EQ(ckpt->tensors[0].dtype, "F32");
    EXPECT_EQ(ckpt->tensors[0].format.encoding, Encoding::kF32);
    EXPECT_EQ(ckpt->tensors[0].extent.bytes, 24U);
  }

  // 2. 0-D Scalar tensor -> mapped to 1-D [1]
  {
    const auto pkl = MakeSyntheticPickle("model.num_batches_tracked", {}, "1", 1);
    std::vector<std::byte> data(4, std::byte{0x01});
    const auto zip = MakeSyntheticZip({
        {"archive/data.pkl", pkl},
        {"archive/data/1", data},
    });

    const auto ckpt = ParsePytorchZip(zip);
    ASSERT_TRUE(ckpt.has_value()) << ckpt.error().ToString();
    ASSERT_EQ(ckpt->tensors.size(), 1U);
    EXPECT_EQ(ckpt->tensors[0].name, "model.num_batches_tracked");
    EXPECT_EQ(ckpt->tensors[0].dims, (std::vector<std::uint64_t>{1}));
    EXPECT_EQ(ckpt->tensors[0].dtype, "F32");
    EXPECT_EQ(ckpt->tensors[0].extent.bytes, 4U);
  }
}

TEST(PytorchZipTest, RejectsMemoizedDictKeysExceedingStringBudget) {
  // Decode a single 1 MiB string, memoize it, then copy it into dictionary
  // keys 65 times (66 MiB total > 64 MiB cap) via SETITEM, SETITEMS, and DICT.
  constexpr std::size_t kKeyBytes = std::size_t{1} << 20U;
  constexpr std::size_t kRepeats = 65;
  const std::string big_key(kKeyBytes, 'k');

  for (const char mode : {'s', 'u', 'd'}) {
    std::vector<std::byte> pkl;
    AppendText(pkl, "\x80\x02");  // PROTO 2
    if (mode == 'd') {
      AppendText(pkl, "(");  // MARK for DICT
    } else {
      AppendText(pkl, "}");                   // EMPTY_DICT
      if (mode == 'u') AppendText(pkl, "(");  // MARK for SETITEMS
    }
    // Push 1 MiB string once and memoize at slot 0, then pair with None.
    AppendText(pkl, "X");  // BINUNICODE
    Append(pkl, kKeyBytes, 4);
    AppendText(pkl, big_key);
    AppendText(pkl, "q");  // BINPUT 0
    Append(pkl, 0, 1);
    AppendText(pkl, "N");  // NONE
    if (mode == 's') AppendText(pkl, "s");

    for (std::size_t i = 1; i < kRepeats; ++i) {
      AppendText(pkl, "h");  // BINGET 0
      Append(pkl, 0, 1);
      AppendText(pkl, "N");  // NONE
      if (mode == 's') AppendText(pkl, "s");
    }
    if (mode == 'u') AppendText(pkl, "u");
    if (mode == 'd') AppendText(pkl, "d");
    AppendText(pkl, ".");

    const auto zip = MakeSyntheticZip({{"archive/data.pkl", pkl}});
    const auto ckpt = ParsePytorchZip(zip);
    ASSERT_FALSE(ckpt.has_value()) << "mode=" << mode;
    EXPECT_EQ(ckpt.error().rule, Rule::kBounds)
        << "mode=" << mode << ": " << ckpt.error().ToString();
  }
}

// A parsed tensor's dtype views a static name, never the parser's pickle
// tree, which is gone once ParsePytorchZip returns: a later parse of a
// different storage type, whose tree takes the freed tree's memory, leaves
// the first checkpoint's dtypes as they were (ASan sees the dangling view
// directly; this catches it without ASan wherever the allocator reuses
// the freed blocks).
TEST(PytorchZipTest, ParsedDtypesOutliveTheParse) {
  const auto parse = [](std::string_view storage, std::uint64_t elem_bytes) {
    const auto pkl = MakeSyntheticPickle("model.dense.weight", {2, 3}, "0", 6, storage);
    const std::vector<std::byte> data(6 * elem_bytes, std::byte{0x42});
    return ParsePytorchZip(MakeSyntheticZip({{"archive/data.pkl", pkl}, {"archive/data/0", data}}));
  };
  const auto f32 = parse("FloatStorage", 4);
  ASSERT_TRUE(f32.has_value()) << f32.error().ToString();
  for (int i = 0; i < 4; ++i) {
    const auto f16 = parse("HalfStorage", 2);
    ASSERT_TRUE(f16.has_value()) << f16.error().ToString();
    ASSERT_EQ(f16->tensors.size(), 1U);
    EXPECT_EQ(f16->tensors[0].dtype, "F16");
  }
  ASSERT_EQ(f32->tensors.size(), 1U);
  EXPECT_EQ(f32->tensors[0].dtype, "F32");
  EXPECT_EQ(f32->tensors[0].format.encoding, Encoding::kF32);
}

TEST(PytorchZipTest, RefusesMaliciousAndUnsupportedInputs) {
  // Non-allowlisted global os.system
  {
    std::vector<std::byte> pkl;
    AppendText(pkl, "\x80\x02");
    AppendText(pkl, "cos\nsystem\n");
    AppendText(pkl, ".");
    const auto zip = MakeSyntheticZip({{"archive/data.pkl", pkl}});
    const auto res = ParsePytorchZip(zip);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().rule, Rule::kUnsupported);
    EXPECT_TRUE(res.error().reason.contains("non-allowlisted global"));
  }

  // Non-allowlisted global builtins.eval
  {
    std::vector<std::byte> pkl;
    AppendText(pkl, "\x80\x02");
    AppendText(pkl, "cbuiltins\neval\n");
    AppendText(pkl, ".");
    const auto zip = MakeSyntheticZip({{"archive/data.pkl", pkl}});
    const auto res = ParsePytorchZip(zip);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().rule, Rule::kUnsupported);
    EXPECT_TRUE(res.error().reason.contains("non-allowlisted global"));
  }

  // Unknown pickle opcode
  {
    std::vector<std::byte> pkl;
    AppendText(pkl, "\x80\x02");
    AppendText(pkl, "\xff");
    const auto zip = MakeSyntheticZip({{"archive/data.pkl", pkl}});
    const auto res = ParsePytorchZip(zip);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().rule, Rule::kUnsupported);
    EXPECT_TRUE(res.error().reason.contains("unsupported pickle opcode"));
  }

  // Compressed ZIP entry
  {
    const auto pkl = MakeSyntheticPickle("weight", {2}, "0", 2);
    const auto zip = MakeSyntheticZip({
        ZipEntry{.name = "archive/data.pkl", .data = pkl, .compression_method = 8},
    });
    const auto res = ParsePytorchZip(zip);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().rule, Rule::kUnsupported);
    EXPECT_TRUE(res.error().reason.contains("compressed ZIP entries are not supported"));
  }

  // Path traversal with ..
  {
    const auto zip = MakeSyntheticZip({
        ZipEntry{.name = "archive/../data.pkl", .data = {}},
    });
    const auto res = ParsePytorchZip(zip);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().rule, Rule::kContainer);
    EXPECT_TRUE(res.error().reason.contains("path traversal"));
  }

  // Path traversal with leading /
  {
    const auto zip = MakeSyntheticZip({
        ZipEntry{.name = "/etc/passwd", .data = {}},
    });
    const auto res = ParsePytorchZip(zip);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().rule, Rule::kContainer);
    EXPECT_TRUE(res.error().reason.contains("path traversal"));
  }

  // Truncated ZIP data
  {
    const auto pkl = MakeSyntheticPickle("weight", {2}, "0", 2);
    auto zip = MakeSyntheticZip({
        ZipEntry{.name = "archive/data.pkl", .data = pkl},
    });
    zip.resize(zip.size() / 2);
    const auto res = ParsePytorchZip(zip);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().rule, Rule::kContainer);
  }
}

TEST(PytorchZipTest, RefusesTensorSizeAndStrideRankMismatch) {
  std::vector<std::byte> p;
  AppendText(p, "\x80\x02");
  AppendText(p, "ccollections\nOrderedDict\n)R(");
  AppendText(p, "X");
  Append(p, 6, 4);
  AppendText(p, "weight");
  AppendText(p, "ctorch._utils\n_rebuild_tensor_v2\n(");
  // storage persistent id: tuple of 5 items, Q (BINPERSID)
  AppendText(p, "(");
  AppendText(p, "X");
  Append(p, 7, 4);
  AppendText(p, "storage");
  AppendText(p, "ctorch\nFloatStorage\n");
  AppendText(p, "X");
  Append(p, 1, 4);
  AppendText(p, "0");
  AppendText(p, "X");
  Append(p, 3, 4);
  AppendText(p, "cpu");
  AppendText(p, "J");
  Append(p, 6, 4);
  AppendText(p, "tQ");
  // offset
  AppendText(p, "K");
  Append(p, 0, 1);
  // size tuple: length 2 (2, 3)
  AppendText(p, "(");
  AppendText(p, "J");
  Append(p, 2, 4);
  AppendText(p, "J");
  Append(p, 3, 4);
  AppendText(p, "t");
  // stride tuple: length 1 (1) -> mismatch!
  AppendText(p, "(");
  AppendText(p, "J");
  Append(p, 1, 4);
  AppendText(p, "t");
  // requires_grad
  AppendText(p, "\x89");
  // backward_hooks
  AppendText(p, "ccollections\nOrderedDict\n)RtRu.");
  std::vector<std::byte> data(6 * 4, std::byte{0x42});
  const auto zip = MakeSyntheticZip({
      {"archive/data.pkl", p},
      {"archive/data/0", data},
  });
  const auto res = ParsePytorchZip(zip);
  ASSERT_FALSE(res.has_value());
  EXPECT_EQ(res.error().rule, Rule::kContainer);
  EXPECT_TRUE(res.error().reason.contains("size and stride rank mismatch")) << res.error().reason;
}

TEST(PytorchZipTest, RefusesCyclicDictionaryInPickle) {
  std::vector<std::byte> p;
  AppendText(p, "\x80\x02");
  AppendText(p, "}");  // EMPTY_DICT
  AppendText(p, "q");  // BINPUT
  Append(p, 1, 1);
  AppendText(p, "(");  // MARK
  AppendText(p, "X");  // BINUNICODE
  Append(p, 4, 4);
  AppendText(p, "self");
  AppendText(p, "h");  // BINGET
  Append(p, 1, 1);
  AppendText(p, "u");  // SETITEMS
  AppendText(p, ".");  // STOP
  const auto zip = MakeSyntheticZip({{"archive/data.pkl", p}});
  const auto res = ParsePytorchZip(zip);
  ASSERT_FALSE(res.has_value());
  EXPECT_EQ(res.error().rule, Rule::kContainer);
  EXPECT_TRUE(res.error().reason.contains("cyclic dictionary in pickle")) << res.error().reason;
}

TEST(PytorchZipTest, RefusesExcessiveDictionaryNestingAndCorruptedZip64Offsets) {
  // 1. Dictionary nesting > 256 levels is refused iteratively without stack overflow
  {
    std::vector<std::byte> p;
    AppendText(p, "\x80\x02");
    AppendText(p, "}");
    for (int d = 0; d < 260; ++d) {
      AppendText(p, "X");
      Append(p, 1, 4);
      AppendText(p, "k");
      AppendText(p, "}");
    }
    for (int d = 0; d < 260; ++d) {
      AppendText(p, "s");  // SETITEM
    }
    AppendText(p, ".");
    const auto zip = MakeSyntheticZip({{"archive/data.pkl", p}});
    const auto res = ParsePytorchZip(zip);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().rule, Rule::kBounds);
    EXPECT_TRUE(res.error().reason.contains("exceeds maximum depth")) << res.error().reason;
  }

  // 2. Corrupted ZIP64 EOCD offset (> file size) is refused without unsigned underflow
  {
    const auto pkl = MakeSyntheticPickle("weight", {2}, "0", 2);
    std::vector<std::byte> data(8, std::byte{0});
    auto zip = MakeSyntheticZip({
        {"archive/data.pkl", pkl},
        {"archive/data/0", data},
    });
    // Corrupt EOCD cd_offset to 0xFFFFFFFF and prepend a fake ZIP64 EOCD locator at eocd_pos - 20
    // pointing to an out-of-bounds offset.
    ASSERT_GE(zip.size(), 42U);
    const std::size_t eocd_pos = zip.size() - 22;
    const std::size_t loc_pos = eocd_pos - 20;
    // Write ZIP64 EOCD locator signature 0x07064b50 at loc_pos
    zip[loc_pos + 0] = std::byte{0x50};
    zip[loc_pos + 1] = std::byte{0x4b};
    zip[loc_pos + 2] = std::byte{0x06};
    zip[loc_pos + 3] = std::byte{0x07};
    // Write zip64_eocd_offset = 0xFFFFFFFFFFFFFF00ULL at loc_pos + 8
    for (std::size_t b = 0; b < 8; ++b) {
      zip[loc_pos + 8 + b] = std::byte{0xFF};
    }
    // Set EOCD cd_offset = 0xFFFFFFFF so parser consults ZIP64 locator
    for (std::size_t b = 0; b < 4; ++b) {
      zip[eocd_pos + 16 + b] = std::byte{0xFF};
    }
    const auto res = ParsePytorchZip(zip);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().rule, Rule::kContainer);
  }

  // 3. Shared diamond DAG of dicts (20 levels, 2^20 > 65536 flattened items) is refused by
  // kMaxFlattenedItems without exponential blowup.
  {
    std::vector<std::byte> p;
    AppendText(p, "\x80\x02");
    AppendText(p, "}");  // leaf dict (memo 1)
    AppendText(p, "q");
    Append(p, 1, 1);
    for (int level = 2; level <= 20; ++level) {
      AppendText(p, "}");  // push new dict (memo `level`)
      AppendText(p, "q");
      Append(p, static_cast<std::uint64_t>(level), 1);
      AppendText(p, "(");
      AppendText(p, "X");
      Append(p, 1, 4);
      AppendText(p, "a");
      AppendText(p, "h");
      Append(p, static_cast<std::uint64_t>(level - 1), 1);
      AppendText(p, "X");
      Append(p, 1, 4);
      AppendText(p, "b");
      AppendText(p, "h");
      Append(p, static_cast<std::uint64_t>(level - 1), 1);
      AppendText(p, "u");
    }
    AppendText(p, ".");
    const auto zip = MakeSyntheticZip({{"archive/data.pkl", p}});
    const auto res = ParsePytorchZip(zip);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().rule, Rule::kBounds);
    EXPECT_TRUE(res.error().reason.contains("exceeds maximum item bound")) << res.error().reason;
  }

  // 4. 50,000-level nested dict chain and self-referential cycle clean up iteratively via
  // PickleArena without recursive shared_ptr stack overflow or leaked reference cycles.
  {
    std::vector<std::byte> p;
    AppendText(p, "\x80\x02");
    AppendText(p, "}");
    for (int d = 0; d < 50000; ++d) {
      AppendText(p, "U");
      Append(p, 1, 1);
      AppendText(p, "k");
      AppendText(p, "}");
    }
    for (int d = 0; d < 50000; ++d) {
      AppendText(p, "s");
    }
    AppendText(p, ".");
    const auto zip = MakeSyntheticZip({{"archive/data.pkl", p}});
    const auto res = ParsePytorchZip(zip);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().rule, Rule::kBounds);

    // Self-referential cycle: root["self"] = root
    std::vector<std::byte> cyc;
    AppendText(cyc, "\x80\x02}q\x01U\x04selfh\x01s.");
    const auto cyc_zip = MakeSyntheticZip({{"archive/data.pkl", cyc}});
    const auto cyc_res = ParsePytorchZip(cyc_zip);
    ASSERT_FALSE(cyc_res.has_value());
    EXPECT_EQ(cyc_res.error().rule, Rule::kContainer);
    EXPECT_TRUE(cyc_res.error().reason.contains("cyclic")) << cyc_res.error().reason;

    // MEMOIZE flood: over 1M MEMOIZE opcodes on a 1-element stack must hit Rule::kBounds
    // instead of growing the memo map unboundedly.
    std::vector<std::byte> memo_flood;
    constexpr std::size_t kFloodCount = (std::size_t{1} << 20U) + 1;
    memo_flood.reserve(kFloodCount + 8);
    AppendText(memo_flood, "\x80\x04N");
    memo_flood.insert(memo_flood.end(), kFloodCount, std::byte{0x94});
    AppendText(memo_flood, ".");
    const auto memo_zip = MakeSyntheticZip({{"archive/data.pkl", memo_flood}});
    const auto memo_res = ParsePytorchZip(memo_zip);
    ASSERT_FALSE(memo_res.has_value());
    EXPECT_EQ(memo_res.error().rule, Rule::kBounds);
    EXPECT_TRUE(memo_res.error().reason.contains("memo")) << memo_res.error().reason;
  }
}

TEST(ImportRealArchivesTest, ValidatesRealCheckpointsIfMounted) {
  // 1. Google Gemma 4 12B QAT W4A16 CT
  const std::filesystem::path gemma_dir =
      "/mnt/llm/checkpoints/hf/google/"
      "gemma-4-12B-it-qat-w4a16-ct@1d2c2d7f2466070e69d6fb3fd5ce9a7d75f2f6ee";
  if (std::filesystem::exists(gemma_dir)) {
    auto c = ReadSafetensors(gemma_dir);
    ASSERT_TRUE(c.has_value()) << c.error().ToString();
    EXPECT_EQ(c->container, "safetensors");
    EXPECT_FALSE(c->tensors.empty());
  }

  // 2. Casperhansen Llama 3.3 70B Instruct AWQ
  const std::filesystem::path llama_awq_dir =
      "/mnt/llm/checkpoints/hf/casperhansen/"
      "llama-3.3-70b-instruct-awq@64d255621f40b42adaf6d1f32a47e1d4534c0f14";
  if (std::filesystem::exists(llama_awq_dir)) {
    auto c = ReadSafetensors(llama_awq_dir);
    ASSERT_TRUE(c.has_value()) << c.error().ToString();
    EXPECT_EQ(c->container, "safetensors");
    EXPECT_FALSE(c->tensors.empty());
  }

  // 3. RedHatAI Llama 3.3 70B Instruct quantized w4a16 (actorder group: kPermutedSplit)
  const std::filesystem::path redhat_dir =
      "/mnt/llm/checkpoints/hf/RedHatAI/"
      "Llama-3.3-70B-Instruct-quantized.w4a16@da23851b92f5ea8023d6c70f790feb8e05269812";
  if (std::filesystem::exists(redhat_dir)) {
    auto c = ReadSafetensors(redhat_dir);
    ASSERT_TRUE(c.has_value()) << c.error().ToString();
    // Every quantized linear is act-order: 80 layers of seven.
    const auto permuted = std::ranges::count_if(c->tensors, [](const Tensor& t) {
      return t.part == PartRole::kInputOrder && t.format.layout == Layout::kPermutedSplit;
    });
    EXPECT_EQ(permuted, 80 * 7);
  }

  // 4. Shuyuej Llama 3.3 70B Instruct GPTQ (desc_act: kPermutedSplit)
  const std::filesystem::path shuyuej_dir =
      "/mnt/llm/checkpoints/hf/shuyuej/"
      "Llama-3.3-70B-Instruct-GPTQ@3a7f7f7d46e362291821aaefb0a38b632f1190a8";
  if (std::filesystem::exists(shuyuej_dir)) {
    auto c = ReadSafetensors(shuyuej_dir);
    ASSERT_TRUE(c.has_value()) << c.error().ToString();
    // Every quantized linear is act-order: 80 layers of seven.
    const auto permuted = std::ranges::count_if(c->tensors, [](const Tensor& t) {
      return t.part == PartRole::kInputOrder && t.format.layout == Layout::kPermutedSplit;
    });
    EXPECT_EQ(permuted, 80 * 7);
  }

  // 5. Kokoro-82M
  const std::filesystem::path kokoro_dir =
      "/mnt/llm/checkpoints/hf/hexgrad/Kokoro-82M@f3ff3571791e39611d31c381e3a41a3af07b4987";
  if (std::filesystem::exists(kokoro_dir)) {
    auto voice = ReadPytorchZipFile(kokoro_dir / "voices" / "af_heart.pt");
    ASSERT_TRUE(voice.has_value()) << voice.error().ToString();
    EXPECT_EQ(voice->container, "pytorch_zip");
    EXPECT_EQ(voice->tensors.size(), 1U);
    EXPECT_EQ(voice->tensors[0].name, "weight");

    auto pth = ReadPytorchZipFile(kokoro_dir / "kokoro-v1_0.pth");
    ASSERT_TRUE(pth.has_value()) << pth.error().ToString();
    EXPECT_EQ(pth->container, "pytorch_zip");
    EXPECT_GE(pth->tensors.size(), 500U);

    auto kdir = ReadCheckpoint(kokoro_dir);
    ASSERT_TRUE(kdir.has_value()) << kdir.error().ToString();
    EXPECT_EQ(kdir->container, "pytorch_zip");
    EXPECT_EQ(kdir->architecture, "kokoro");
    EXPECT_GE(kdir->tensors.size(), 550U);
  }
}

TEST(ImportRealArchivesTest, ReadAllArchivedM35Exl3Checkpoints) {
  struct Case {
    std::string_view path;
    std::string_view expected_arch;
    format::Codebook expected_codebook;
  };
  const std::array<Case, 18> kCases = {{
      {"/mnt/llm/checkpoints/hf/benthecarman/"
       "MiMo-V2.6-Flash-RL-exl3@5ae87b830eb950c705967aea6130601a8e1f74a5",
       "mimo_v2", format::Codebook::kMul1},
      {"/mnt/llm/checkpoints/hf/turboderp/"
       "Mistral-Small-4-119B-2603-exl3@0c2fc726b6be9359236c75eed71eda97ddc2a156",
       "mistral3", format::Codebook::kMul1},
      {"/mnt/llm/checkpoints/hf/turboderp/"
       "Mistral-Small-4-119B-2603-exl3@1aabb209e7961258acea420e9e62b45c5bb80351",
       "mistral3", format::Codebook::kMul1},
      {"/mnt/llm/checkpoints/hf/turboderp/"
       "Mistral-Small-4-119B-2603-exl3@2a11afcd95023bbe7e840cfe9978e85d6526c6d1",
       "mistral3", format::Codebook::kMul1},
      {"/mnt/llm/checkpoints/hf/turboderp/"
       "Muse-Glimmer-30B-exl3@cbe266d6c3be4476bf7f47ae7cf8402d990a2bdc",
       "muse_glimmer", format::Codebook::kMul1},
      {"/mnt/llm/checkpoints/hf/turboderp/"
       "Qwen3.8-27B-exl3@113cf7ab958054860e43fb7f3063b1af19171095",
       "qwen3_5", format::Codebook::kMul1},
      {"/mnt/llm/checkpoints/hf/turboderp/"
       "Qwen3.8-27B-exl3@86b95530f9d365d90dd24d01a997a8de0cdf6c55",
       "qwen3_5", format::Codebook::kMul1},
      {"/mnt/llm/checkpoints/hf/turboderp/"
       "Qwen3.8-Flash-Next-exl3@69e33439ae950f17bcbe95c98f117d80f759ab6d",
       "qwen4_exp", format::Codebook::kMul1},
      {"/mnt/llm/checkpoints/hf/turboderp/"
       "gemma-4-26B-A4B-it-exl3@5b468457d26d607826eade1abd086dc9119000f2",
       "gemma4", format::Codebook::kMcg},
      {"/mnt/llm/checkpoints/hf/turboderp/"
       "gemma-4-26B-A4B-it-exl3@7102602329b793263e5490c7a575d5364e6052cb",
       "gemma4", format::Codebook::kMcg},
      {"/mnt/llm/checkpoints/hf/turboderp/"
       "gemma-4-26B-A4B-it-exl3@d20a0b4062b632525d9e2263a170e9b0de1cbde4",
       "gemma4", format::Codebook::kMcg},
      {"/mnt/llm/checkpoints/hf/turboderp/"
       "gemma-4-26B-A4B-it-exl3@fcd233b05c0b89563035be29e26d681fbf2bcc1d",
       "gemma4", format::Codebook::kMcg},
      {"/mnt/llm/checkpoints/hf/turboderp/"
       "gemma-4-31b-it-exl3@13e18523c7f3114b020544e4e5639e56c71d0c3a",
       "gemma4", format::Codebook::kMul1},
      {"/mnt/llm/checkpoints/hf/turboderp/"
       "gemma-4-31b-it-exl3@37c1d76c7d1a43592f97078478948447e1f98cea",
       "gemma4", format::Codebook::kMul1},
      {"/mnt/llm/checkpoints/hf/turboderp/"
       "gemma-4-31b-it-exl3@5b4652179c3b1ffc88d108e9181151f94f0bbb46",
       "gemma4", format::Codebook::kMul1},
      {"/mnt/llm/checkpoints/hf/turboderp/"
       "gemma-4-31b-it-exl3@d27c062bce9ded8a4468524d987826a048c98a91",
       "gemma4", format::Codebook::kMcg},
      {"/mnt/llm/checkpoints/hf/turboderp/"
       "gemma-4-31b-it-exl3@d72250d4ee4c0f348a788287dbba332be43931b7",
       "gemma4", format::Codebook::kMul1},
      {"/mnt/llm/checkpoints/hf/turboderp/"
       "gpt-oss-120b-exl3@2afc5709f5cd74889dbf1ce0932b03f33edec515",
       "gpt_oss", format::Codebook::kMul1},
  }};

  for (const auto& c_info : kCases) {
    if (!std::filesystem::exists(c_info.path)) {
      continue;
    }
    auto cp = ReadCheckpoint(c_info.path);
    if (!cp.has_value()) {
      ADD_FAILURE() << "Failed to read EXL3 checkpoint " << c_info.path << ": "
                    << cp.error().ToString();
      continue;
    }
    EXPECT_EQ(cp->container, "exl3");
    EXPECT_EQ(cp->quantization, "exl3");

    std::uint32_t trellis_count = 0;
    std::array<std::uint32_t, 9> bit_histogram{};
    for (const auto& tensor : cp->tensors) {
      if (tensor.format.encoding == format::Encoding::kExl3Trellis) {
        if (tensor.part == format::PartRole::kCodes) {
          ++trellis_count;
          const auto bits = tensor.format.params.k_bits;
          if (bits >= 1 && bits <= 8) {
            ++bit_histogram[bits];
          }
        }
        EXPECT_EQ(tensor.format.params.codebook, c_info.expected_codebook);
      }
    }
    EXPECT_GT(trellis_count, 0U) << "No EXL3 trellis tensors found in " << c_info.path;
  }
}

TEST(ImportRealArchivesTest, NormalizeGemma4DenseAndMoeExl3Checkpoints) {
  struct Case {
    std::string_view path;
    bool is_moe;
    format::Codebook expected_codebook;
    std::uint32_t expected_experts;
  };
  const std::array<Case, 3> kCases = {{
      {"/mnt/llm/checkpoints/hf/turboderp/"
       "gemma-4-31b-it-exl3@13e18523c7f3114b020544e4e5639e56c71d0c3a",
       false, format::Codebook::kMul1, 0},
      {"/mnt/llm/checkpoints/hf/turboderp/"
       "gemma-4-31b-it-exl3@d27c062bce9ded8a4468524d987826a048c98a91",
       false, format::Codebook::kMcg, 0},
      {"/mnt/llm/checkpoints/hf/turboderp/"
       "gemma-4-26B-A4B-it-exl3@5b468457d26d607826eade1abd086dc9119000f2",
       true, format::Codebook::kMcg, 128},
  }};

  for (const auto& c_info : kCases) {
    if (!std::filesystem::exists(c_info.path)) {
      continue;
    }
    auto cp = ReadCheckpoint(c_info.path);
    ASSERT_TRUE(cp.has_value()) << "Failed to read " << c_info.path << ": "
                                << cp.error().ToString();

    auto plan = Normalize(std::move(*cp), {4ULL << 30U, 1ULL << 48U});
    ASSERT_TRUE(plan.has_value()) << "Failed to normalize " << c_info.path << ": "
                                  << plan.error().ToString();

    auto valid = components::ValidateSpec(plan->spec(), plan->canonical().tensors);
    EXPECT_TRUE(valid.has_value())
        << "Failed to validate spec for " << c_info.path << ": " << valid.error();

    if (c_info.is_moe) {
      bool found_expert_tensor = false;
      for (const auto& tensor : plan->canonical().tensors) {
        if (tensor.experts) {
          found_expert_tensor = true;
          EXPECT_EQ(tensor.format.shape.rank, 3U);
          EXPECT_EQ(tensor.format.shape.ne[2], c_info.expected_experts);
          if (tensor.format.encoding == format::Encoding::kExl3Trellis) {
            EXPECT_EQ(tensor.format.params.codebook, c_info.expected_codebook);
          }
        }
      }
      EXPECT_TRUE(found_expert_tensor) << "Expected assembled expert tensors in " << c_info.path;
    }
  }
}

TEST_F(ImportSafetensorsFilesTest, CompressedTensorsAsymmetricZeroPointsMultiGroupAndRegexIgnore) {
  constexpr NormalizationLimits kFunded{std::uint64_t{2} << 30U, std::uint64_t{1} << 45U};
  const std::string config = R"({
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "max_position_embeddings": 128,
    "rms_norm_eps": 0.000001,
    "rope_theta": 10000,
    "hidden_act": "silu",
    "vocab_size": 16,
    "tie_word_embeddings": false,
    "quantization_config": {
      "quant_method": "compressed-tensors",
      "format": "pack-quantized",
      "ignore": ["re:^lm_head$", "re:.*\\.mlp\\.(gate|up|down)_proj$"],
      "config_groups": {
        "group_0": {
          "weights": {
            "num_bits": 4,
            "group_size": 32,
            "strategy": "group",
            "symmetric": false
          }
        },
        "group_1": {
          "ignore": ["re:.*\\.self_attn\\.(o_proj|v_proj)$"],
          "weights": {
            "num_bits": 4,
            "group_size": 32,
            "strategy": "group",
            "symmetric": false
          }
        }
      }
    }
  })";

  // q_proj: N=64, K=64, group=32 -> G=2, N/pack=8 (non-square [N/pack, G] = [8, 2]).
  // k_proj: N=16 (Wait: kv_heads=2 * head_dim=32 = 64; let's test [N/pack, G] = [8, 2] on q_proj
  // and [G, N/pack] = [2, 8] on k_proj, plus direct PartRoutePlan::AffineUnpack on square G ==
  // N/pack).
  std::vector<Entry> entries{
      E("model.embed_tokens.weight", "F16", {16, 64}),
      E("model.norm.weight", "F16", {64}),
      E("lm_head.weight", "F16", {16, 64}),
      E("model.layers.0.input_layernorm.weight", "F16", {64}),
      E("model.layers.0.post_attention_layernorm.weight", "F16", {64}),
      // q_proj: row-packed [N, K/8] = [64, 8], scale [N, G] = [64, 2], zero_point [N/8, G] = [8, 2]
      E("model.layers.0.self_attn.q_proj.weight_packed", "I32", {64, 8}),
      E("model.layers.0.self_attn.q_proj.weight_scale", "F16", {64, 2}),
      E("model.layers.0.self_attn.q_proj.weight_zero_point", "I32", {8, 2}),
      // k_proj: row-packed [N, K/8] = [64, 8], scale [N, G] = [64, 2], zero_point [G, N/8] = [2, 8]
      E("model.layers.0.self_attn.k_proj.weight_packed", "I32", {64, 8}),
      E("model.layers.0.self_attn.k_proj.weight_scale", "F16", {64, 2}),
      E("model.layers.0.self_attn.k_proj.weight_zero_point", "I32", {2, 8}),
      // v_proj and o_proj excluded via group_1 ignore regex; mlp excluded via top-level ignore
      // regex
      E("model.layers.0.self_attn.v_proj.weight", "F16", {64, 64}),
      E("model.layers.0.self_attn.o_proj.weight", "F16", {64, 64}),
      E("model.layers.0.mlp.gate_proj.weight", "F16", {128, 64}),
      E("model.layers.0.mlp.up_proj.weight", "F16", {128, 64}),
      E("model.layers.0.mlp.down_proj.weight", "F16", {64, 128}),
  };

  Write(dir_ / "config.json", config);
  Write(dir_ / "model.safetensors", Shard(entries));

  auto cp = ReadSafetensors(dir_);
  ASSERT_TRUE(cp.has_value()) << cp.error().ToString();

  // Verify q_proj zero point has row_packed_zeros set, while k_proj does not.
  const Tensor* q_zp = cp->FindTensor("model.layers.0.self_attn.q_proj.weight_zero");
  const Tensor* k_zp = cp->FindTensor("model.layers.0.self_attn.k_proj.weight_zero");
  ASSERT_NE(q_zp, nullptr);
  ASSERT_NE(k_zp, nullptr);
  ASSERT_TRUE(q_zp->affine_pack.has_value());
  ASSERT_TRUE(k_zp->affine_pack.has_value());
  EXPECT_TRUE(q_zp->affine_pack->row_packed_zeros);
  EXPECT_FALSE(k_zp->affine_pack->row_packed_zeros);

  auto plan = Normalize(std::move(*cp), kFunded);
  ASSERT_TRUE(plan.has_value()) << plan.error().ToString();

  // Verify PartRoutePlan::AffineUnpack on row-packed [N/pack, G] vs [G, N/pack] (including square
  // G == N/pack: K=64, group=32 -> G=2, N=16 -> N/pack=2).
  {
    AffinePackInfo row_packed_info{
        .kind = AffinePackKind::kGptqZeros,
        .k = 64,
        .n = 16,
        .group = 32,
        .bits = 4,
        .scale_bytes = 2,
        .gptq_v1_offset = false,
        .row_packed_zeros = true,
    };
    auto rp_plan = PartRoutePlan::AffineUnpack(row_packed_info);
    ASSERT_TRUE(rp_plan.has_value()) << rp_plan.error().ToString();
    // Input is [N/8 = 2, G = 2] of U32:
    // c=0, g=0: nibbles 0..7 = 1..8 (0x87654321)
    // c=0, g=1: nibbles 0..7 = 9..15,0 (0x0FEDCBA9)
    // c=1, g=0: nibbles 0..7 = 2..9 (0x98765432)
    // c=1, g=1: nibbles 0..7 = 3..10 (0xA9876543)
    const std::array<std::uint32_t, 4> in_words = {
        0x87654321U,
        0x0FEDCBA9U,
        0x98765432U,
        0xA9876543U,
    };
    std::vector<std::byte> ws(static_cast<std::size_t>(rp_plan->workspace_bytes()));
    auto exec = rp_plan->Start(ws);
    ASSERT_TRUE(exec.has_value()) << exec.error().ToString();
    std::vector<std::byte> out(static_cast<std::size_t>(rp_plan->output_bytes()));
    ASSERT_TRUE(exec->Consume(0, std::as_bytes(std::span(in_words)),
                              [&](std::uint64_t at,
                                  std::span<const std::byte> bytes) -> std::expected<void, Error> {
                                std::memcpy(out.data() + at, bytes.data(), bytes.size());
                                return {};
                              })
                    .has_value());
    // Row n=0 (c=0, p=0): g=0 -> 1, g=1 -> 9 -> byte 0x91
    // Row n=1 (c=0, p=1): g=0 -> 2, g=1 -> 10 -> byte 0xA2
    // Row n=8 (c=1, p=0): g=0 -> 2, g=1 -> 3 -> byte 0x32
    EXPECT_EQ(out[0], std::byte{0x91});
    EXPECT_EQ(out[1], std::byte{0xA2});
    EXPECT_EQ(out[8], std::byte{0x32});
  }
}

// ScalarFold::kDivide's divisor is read when the import is planned: its one
// F32 value goes to the dividend's route and its bytes are a semantic
// receipt (provenance-hashed, as CSF exceptions and g_idx are); a divisor
// that is zero, not finite, or not marked as consumed is refused.
TEST_F(ImportSafetensorsFilesTest, PlanningReadsAndHashesAScalarDivisor) {
  constexpr NormalizationLimits kFunded{std::uint64_t{2} << 30U, std::uint64_t{1} << 45U};
  const std::string den_name = "model.layers.0.mlp.down_proj.weight_outer_scale_denominator";
  auto entries = TinyQwen2HfEntries();
  std::erase_if(entries,
                [](const Entry& e) { return e.name == "model.layers.0.mlp.down_proj.weight"; });
  for (auto& e : Nvfp4("model.layers.0.mlp.down_proj", 8, 16, true, false)) entries.push_back(e);
  entries.push_back(E(den_name, "F32", {1}));
  auto config = TinyQwen2HfConfig();
  config.insert(
      config.rfind('}'),
      R"(,"quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4","group_size":16})");
  const auto write = [&](float denominator) {
    auto shard = Shard(entries);
    std::uint64_t header = 0;
    for (unsigned b = 0; b < 8; ++b) header |= std::to_integer<std::uint64_t>(shard[b]) << (8 * b);
    std::uint64_t at = 8 + header;
    for (const auto& e : entries) {
      if (e.name == den_name) std::memcpy(shard.data() + at, &denominator, 4);
      at += e.bytes;
    }
    Write(dir_ / "config.json", config);
    Write(dir_ / "model.safetensors", shard);
    return std::bit_cast<std::array<std::byte, 4>>(denominator);
  };
  const auto plan_with = [&](float denominator, bool marked = true) {
    const auto bytes = write(denominator);
    auto cp = ReadSafetensors(dir_);
    EXPECT_TRUE(cp) << Failed(cp, &Error::ToString).value_or("");
    if (!cp)
      return std::pair{std::expected<NormalizedPlan, Error>(std::unexpected(Error{})), bytes};
    const auto di = static_cast<std::size_t>(
        std::ranges::find(cp->tensors, den_name, &Tensor::name) - cp->tensors.begin());
    EXPECT_LT(di, cp->tensors.size());
    for (auto& t : cp->tensors)
      if (t.name == "model.layers.0.mlp.down_proj.weight_scale_2") {
        t.scalar_storage = Encoding::kF32;
        t.scalar_fold = ScalarFold::kDivide;
        t.scalar_divisor_tensor = di;
      }
    cp->tensors[di].divisor = marked;
    return std::pair{Normalize(std::move(*cp), kFunded), bytes};
  };
  base::Sha256Digest first{};
  for (const float denominator : {2688.0F, 448.0F}) {
    auto [plan, bytes] = plan_with(denominator);
    ASSERT_TRUE(plan) << Failed(plan, &Error::ToString).value_or("");
    const auto receipts = std::ranges::count_if(plan->semantic(), [&](const SemanticReceipt& r) {
      return r.extent.bytes == 4 && r.sha256 == base::Sha256{}.Update(bytes).Finish();
    });
    EXPECT_EQ(receipts, 1) << denominator;
    if (denominator == 2688.0F)
      first = base::Sha256{}.Update(bytes).Finish();
    else
      EXPECT_NE(first, base::Sha256{}.Update(bytes).Finish());
  }
  for (const float bad : {0.0F, -0.0F, std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::quiet_NaN()}) {
    auto [plan, bytes] = plan_with(bad);
    ASSERT_FALSE(plan) << bad;
    EXPECT_EQ(plan.error().rule, Rule::kQuantization) << bad;
  }
  EXPECT_FALSE(plan_with(2688.0F, false).first);  // the divisor not consumed
}

TEST_F(ImportSafetensorsFilesTest, NormalizesGptOssMxfp4AndDeinterleavesGateUp) {
  constexpr NormalizationLimits kFunded{std::uint64_t{2} << 30U, std::uint64_t{1} << 45U};
  const std::string config = R"({
    "model_type": "gpt_oss",
    "architectures": ["GptOssForCausalLM"],
    "hidden_size": 32,
    "intermediate_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 16,
    "max_position_embeddings": 256,
    "initial_context_length": 128,
    "rms_norm_eps": 0.00001,
    "rope_theta": 150000.0,
    "rope_scaling": {
      "rope_type": "yarn",
      "factor": 2.0,
      "original_max_position_embeddings": 128,
      "beta_fast": 32.0,
      "beta_slow": 1.0,
      "truncate": false
    },
    "sliding_window": 64,
    "layer_types": ["sliding_attention", "full_attention"],
    "num_local_experts": 4,
    "experts_per_token": 2,
    "swiglu_limit": 7.0,
    "attention_bias": true,
    "hidden_act": "silu",
    "vocab_size": 16,
    "tie_word_embeddings": false,
    "quantization_config": {
      "quant_method": "mxfp4",
      "modules_to_not_convert": [
        "model.layers.*.self_attn",
        "model.layers.*.mlp.router",
        "model.embed_tokens",
        "lm_head"
      ]
    }
  })";

  auto make_layer = [](std::vector<Entry>& entries, int l) {
    const std::string p = std::format("model.layers.{}", l);
    entries.push_back(E(p + ".input_layernorm.weight", "BF16", {32}));
    entries.push_back(E(p + ".post_attention_layernorm.weight", "BF16", {32}));
    entries.push_back(E(p + ".self_attn.q_proj.weight", "BF16", {32, 32}));
    entries.push_back(E(p + ".self_attn.q_proj.bias", "BF16", {32}));
    entries.push_back(E(p + ".self_attn.k_proj.weight", "BF16", {16, 32}));
    entries.push_back(E(p + ".self_attn.k_proj.bias", "BF16", {16}));
    entries.push_back(E(p + ".self_attn.v_proj.weight", "BF16", {16, 32}));
    entries.push_back(E(p + ".self_attn.v_proj.bias", "BF16", {16}));
    entries.push_back(E(p + ".self_attn.o_proj.weight", "BF16", {32, 32}));
    entries.push_back(E(p + ".self_attn.o_proj.bias", "BF16", {32}));
    entries.push_back(E(p + ".self_attn.sinks", "BF16", {2}));
    entries.push_back(E(p + ".mlp.router.weight", "BF16", {4, 32}));
    entries.push_back(E(p + ".mlp.router.bias", "BF16", {4}));
    // E=4, F=32 (2*F=64), W=32 -> G = 32/32 = 1.
    entries.push_back(E(p + ".mlp.experts.gate_up_proj_blocks", "U8", {4, 64, 1, 16}));
    entries.push_back(E(p + ".mlp.experts.gate_up_proj_scales", "U8", {4, 64, 1}));
    entries.push_back(E(p + ".mlp.experts.gate_up_proj_bias", "BF16", {4, 64}));
    entries.push_back(E(p + ".mlp.experts.down_proj_blocks", "U8", {4, 32, 1, 16}));
    entries.push_back(E(p + ".mlp.experts.down_proj_scales", "U8", {4, 32, 1}));
    entries.push_back(E(p + ".mlp.experts.down_proj_bias", "BF16", {4, 32}));
  };

  std::vector<Entry> entries{
      E("model.embed_tokens.weight", "BF16", {16, 32}),
      E("model.norm.weight", "BF16", {32}),
      E("lm_head.weight", "BF16", {16, 32}),
  };
  make_layer(entries, 0);
  make_layer(entries, 1);

  Write(dir_ / "config.json", config);
  Write(dir_ / "model.safetensors", Shard(entries));

  auto cp = ReadSafetensors(dir_);
  ASSERT_TRUE(cp.has_value()) << cp.error().ToString();
  EXPECT_EQ(cp->quantization, "mxfp4");

  const Tensor* gate_w = cp->FindTensor("model.layers.0.mlp.experts.gate_proj.weight");
  const Tensor* up_w = cp->FindTensor("model.layers.0.mlp.experts.up_proj.weight");
  ASSERT_NE(gate_w, nullptr);
  ASSERT_NE(up_w, nullptr);
  ASSERT_TRUE(gate_w->affine_pack.has_value());
  ASSERT_TRUE(up_w->affine_pack.has_value());
  EXPECT_EQ(gate_w->affine_pack->kind, AffinePackKind::kDeinterleaveRows);
  EXPECT_EQ(up_w->affine_pack->kind, AffinePackKind::kDeinterleaveRows);
  EXPECT_FALSE(gate_w->affine_pack->odd_rows);
  EXPECT_TRUE(up_w->affine_pack->odd_rows);

  // Verify deinterleaving route execution extracts even rows for gate and odd rows for up.
  {
    auto gate_route = PartRoutePlan::AffineUnpack(*gate_w->affine_pack);
    auto up_route = PartRoutePlan::AffineUnpack(*up_w->affine_pack);
    ASSERT_TRUE(gate_route.has_value()) << gate_route.error().ToString();
    ASSERT_TRUE(up_route.has_value()) << up_route.error().ToString();
    EXPECT_EQ(gate_route->workspace_bytes(), 0U);
    EXPECT_EQ(up_route->workspace_bytes(), 0U);
    std::vector<std::byte> src(static_cast<std::size_t>(gate_route->input_bytes()));
    for (std::size_t row = 0; row < 4 * 64; ++row) {
      std::memset(src.data() + row * 16, static_cast<int>(row & 0xFFU), 16);
    }
    std::vector<std::byte> gate_out(static_cast<std::size_t>(gate_route->output_bytes()));
    std::vector<std::byte> up_out(static_cast<std::size_t>(up_route->output_bytes()));
    auto g_exec = gate_route->Start({});
    auto u_exec = up_route->Start({});
    ASSERT_TRUE(g_exec.has_value());
    ASSERT_TRUE(u_exec.has_value());
    // The two halves read one source run at once, so the writer lets them
    // interleave: neither borrows the publication's shared workspace.
    EXPECT_FALSE(g_exec->borrows_workspace());
    EXPECT_FALSE(u_exec->borrows_workspace());
    // Feed in 17-byte unaligned chunks to exercise streaming across row boundaries.
    for (std::size_t pos = 0; pos < src.size(); pos += 17) {
      const std::size_t n = std::min<std::size_t>(17, src.size() - pos);
      ASSERT_TRUE(g_exec
                      ->Consume(pos, std::span(src).subspan(pos, n),
                                [&](std::uint64_t at,
                                    std::span<const std::byte> b) -> std::expected<void, Error> {
                                  std::memcpy(gate_out.data() + at, b.data(), b.size());
                                  return {};
                                })
                      .has_value());
      ASSERT_TRUE(u_exec
                      ->Consume(pos, std::span(src).subspan(pos, n),
                                [&](std::uint64_t at,
                                    std::span<const std::byte> b) -> std::expected<void, Error> {
                                  std::memcpy(up_out.data() + at, b.data(), b.size());
                                  return {};
                                })
                      .has_value());
    }
    for (std::size_t r = 0; r < 4 * 32; ++r) {
      EXPECT_EQ(gate_out[r * 16], static_cast<std::byte>((2 * r) & 0xFFU));
      EXPECT_EQ(up_out[r * 16], static_cast<std::byte>((2 * r + 1) & 0xFFU));
    }
  }

  auto plan = Normalize(std::move(*cp), kFunded);
  ASSERT_TRUE(plan.has_value()) << plan.error().ToString();
  auto valid = components::ValidateSpec(plan->spec(), plan->canonical().tensors);
  EXPECT_TRUE(valid.has_value()) << valid.error();
  // The BF16 attention biases and sinks, whose roles take F32 or F16 and
  // F32, are widened to F32 here, once; so are the BF16 norms and router
  // bias, whose roles take BF16 but read them as F32 only (WeightRole::
  // f32_read, NV4P-GLIM); the bulk weights stay as stored.
  const auto encoding = [&](std::string_view name) {
    const auto& tensors = plan->canonical().tensors;
    const auto at = std::ranges::find(tensors, name, &spec::SourceTensor::name);
    EXPECT_NE(at, tensors.end()) << name;
    return at == tensors.end() ? Encoding::kI32 : at->format.encoding;
  };
  for (const char* widened :
       {"blk.0.attn_q.bias", "blk.0.attn_k.bias", "blk.0.attn_v.bias", "blk.0.attn_output.bias",
        "blk.1.attn_sinks.weight", "blk.1.ffn_down_exps.bias", "blk.0.attn_norm.weight",
        "blk.0.ffn_gate_inp.bias"})
    EXPECT_EQ(encoding(widened), Encoding::kF32) << widened;
  for (const char* kept : {"blk.0.attn_q.weight", "token_embd.weight"})
    EXPECT_EQ(encoding(kept), Encoding::kBF16) << kept;
}

// A flattened config array's element names its parent key (the one rule
// normalize.cc Classify and the image pipeline's component configs share).
TEST(ImportCheckpointTest, FlattenedArrayParentNamesOnlyDecimalElements) {
  for (const auto& [key, parent] : std::array<std::pair<std::string_view, std::string_view>, 4>{{
           {"small_pair.0", "small_pair"},
           {"rope_scaling.mrope_section.12", "rope_scaling.mrope_section"},
           {"id2label.0.1", "id2label.0"},
           {"a.007", "a"},
       }}) {
    const auto got = FlattenedArrayParent(key);
    ASSERT_TRUE(got.has_value()) << key;
    EXPECT_EQ(*got, parent) << key;
  }
  for (const std::string_view key :
       {"", "small_pair", "small_pair.", "small_pair.x1", "small_pair.1x", ".0", "a.-1"}) {
    EXPECT_FALSE(FlattenedArrayParent(key).has_value()) << key;
  }
}

TEST(PytorchZipTest, Zip64PartialExtraFieldPickleNodeCapAndSelfBuildSafety) {
  // 1. G7: ZIP64 extra field (0x0001) when only uncompressed_size == 0xFFFFFFFF (8-byte field)
  // while compressed_size and local_header_offset fit in 32 bits.
  {
    const auto pkl = MakeSyntheticPickle("weight", {2}, "0", 2);
    std::vector<std::byte> data(8, std::byte{0x11});
    std::vector<std::byte> zip;
    const auto write_entry = [&](std::string_view name, std::span<const std::byte> payload,
                                 std::uint32_t& out_offset) {
      out_offset = static_cast<std::uint32_t>(zip.size());
      AppendText(zip, "\x50\x4b\x03\x04");
      Append(zip, 45, 2);
      Append(zip, 0, 2);
      Append(zip, 0, 2);
      Append(zip, 0, 4);
      Append(zip, 0, 4);
      Append(zip, payload.size(), 4);
      Append(zip, payload.size(), 4);
      Append(zip, name.size(), 2);
      Append(zip, 0, 2);
      AppendText(zip, name);
      zip.insert(zip.end(), payload.begin(), payload.end());
    };
    std::uint32_t pkl_off = 0;
    std::uint32_t data_off = 0;
    write_entry("archive/data.pkl", pkl, pkl_off);
    write_entry("archive/data/0", data, data_off);

    const auto cd_offset = static_cast<std::uint32_t>(zip.size());
    // Entry 0 (data.pkl): standard 32-bit
    AppendText(zip, "\x50\x4b\x01\x02");
    Append(zip, 45, 2);
    Append(zip, 45, 2);
    Append(zip, 0, 2);
    Append(zip, 0, 2);
    Append(zip, 0, 4);
    Append(zip, 0, 4);
    Append(zip, pkl.size(), 4);
    Append(zip, pkl.size(), 4);
    Append(zip, 16, 2);
    Append(zip, 0, 2);
    Append(zip, 0, 2);
    Append(zip, 0, 2);
    Append(zip, 0, 2);
    Append(zip, 0, 4);
    Append(zip, pkl_off, 4);
    AppendText(zip, "archive/data.pkl");

    // Entry 1 (data/0): uncomp_size = 0xFFFFFFFF in 32-bit header, 8-byte ZIP64 extra field with
    // true uncomp_size = 8, while comp_size = 8 and local_offset = data_off (< 4 GiB).
    AppendText(zip, "\x50\x4b\x01\x02");
    Append(zip, 45, 2);
    Append(zip, 45, 2);
    Append(zip, 0, 2);
    Append(zip, 0, 2);
    Append(zip, 0, 4);
    Append(zip, 0, 4);
    Append(zip, data.size(), 4);    // comp_size (32-bit)
    Append(zip, 0xFFFFFFFFULL, 4);  // uncomp_size sentinel -> triggers 8-byte ZIP64 field
    Append(zip, 14, 2);             // name_len ("archive/data/0")
    Append(zip, 12, 2);             // extra_len (4-byte header + 8-byte uncomp_size)
    Append(zip, 0, 2);
    Append(zip, 0, 2);
    Append(zip, 0, 2);
    Append(zip, 0, 4);
    Append(zip, data_off, 4);  // 32-bit local_offset (must NOT be overwritten!)
    AppendText(zip, "archive/data/0");
    Append(zip, 0x0001, 2);       // ZIP64 tag
    Append(zip, 8, 2);            // 8 bytes: only uncomp_size
    Append(zip, data.size(), 8);  // 64-bit uncomp_size = 8

    const auto cd_size = static_cast<std::uint32_t>(zip.size() - cd_offset);
    AppendText(zip, "\x50\x4b\x05\x06");
    Append(zip, 0, 2);
    Append(zip, 0, 2);
    Append(zip, 2, 2);
    Append(zip, 2, 2);
    Append(zip, cd_size, 4);
    Append(zip, cd_offset, 4);
    Append(zip, 0, 2);

    const auto parsed = ParsePytorchZip(zip);
    ASSERT_TRUE(parsed.has_value()) << parsed.error().ToString();
    ASSERT_EQ(parsed->tensors.size(), 1U);
    EXPECT_EQ(parsed->tensors[0].extent.bytes, 8U);
  }

  // 2. G8: Pickle BUILD ('b') where state aliases obj on stack (self-append safety, no UB)
  {
    const auto pkl_base = MakeSyntheticPickle("weight", {2}, "0", 2);
    // Construct a pickle that builds a dict, memoizes it as 99, puts a tensor in it, then runs
    // BUILD with state == obj (h\x63 h\x63 b).
    std::vector<std::byte> p(pkl_base.begin(), pkl_base.end() - 1);  // strip trailing '.'
    AppendText(p, "qchcb.");
    std::vector<std::byte> data(8, std::byte{0});
    const auto zip = MakeSyntheticZip({
        {"archive/data.pkl", p},
        {"archive/data/0", data},
    });
    // Self-BUILD duplicates the "weight" entry in the dict, which Flatten then refuses as a
    // duplicate tensor name without triggering vector self-insert UB.
    const auto res = ParsePytorchZip(zip);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().rule, Rule::kContainer);
    EXPECT_TRUE(res.error().reason.contains("duplicate tensor name")) << res.error().reason;
  }

  // 3. G6: Pickle container item cap (repeated BUILD doubling a dict's items past 2^20)
  {
    std::vector<std::byte> p;
    AppendText(p, "\x80\x02}q\x01(U\x01kK\x01u");
    for (int i = 0; i < 22; ++i) {
      AppendText(p,
                 "h\x01"
                 "b");  // doubles dict_items each iteration: 2^22 > kMaxPickleStackItems
    }
    AppendText(p, ".");
    const auto zip = MakeSyntheticZip({{"archive/data.pkl", p}});
    const auto res = ParsePytorchZip(zip);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().rule, Rule::kBounds);
    EXPECT_TRUE(res.error().reason.contains("exceed") || res.error().reason.contains("cap"))
        << res.error().reason;
  }
}

TEST_F(ImportSafetensorsFilesTest, RefusesDuplicateTensorNamesAcrossReadersAndNormalize) {
  // 1. Safetensors single-shard header with duplicate tensor key
  {
    const std::string header = R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},)"
                               R"("a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}})";
    std::vector<std::byte> raw;
    Append(raw, header.size(), 8);
    AppendText(raw, header);
    raw.resize(raw.size() + 8, std::byte{0});
    const auto parsed = ParseSafetensors(raw, kConfig);
    ASSERT_FALSE(parsed.has_value());
    EXPECT_EQ(parsed.error().rule, Rule::kContainer);
    EXPECT_TRUE(parsed.error().reason.contains("duplicate tensor name") ||
                parsed.error().reason.contains("not valid JSON"))
        << parsed.error().reason;
  }

  // 2. Safetensors shard index weight_map with duplicate tensor key
  {
    Write(dir_ / "config.json", kConfig);
    Write(dir_ / "model.safetensors.index.json",
          R"({"weight_map":{"a":"model-00001-of-00002.safetensors",)"
          R"("a":"model-00002-of-00002.safetensors"}})");
    Write(dir_ / "model-00001-of-00002.safetensors", Shard({E("a", "F32", {1})}));
    Write(dir_ / "model-00002-of-00002.safetensors", Shard({E("a", "F32", {1})}));
    const auto res = ReadSafetensors(dir_);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().rule, Rule::kConfig);
    EXPECT_TRUE(res.error().reason.contains("duplicate tensor name") ||
                res.error().reason.contains("not valid JSON"))
        << res.error().reason;
  }

  // 3. Preflight/Normalize refuses Checkpoint with duplicate tensor names
  {
    const std::string cfg = R"({
      "model_type": "llama",
      "architectures": ["LlamaForCausalLM"],
      "hidden_size": 32,
      "intermediate_size": 64,
      "num_hidden_layers": 1,
      "num_attention_heads": 2,
      "num_key_value_heads": 1,
      "head_dim": 16,
      "max_position_embeddings": 128,
      "rms_norm_eps": 0.000001,
      "rope_theta": 10000,
      "hidden_act": "silu",
      "vocab_size": 10,
      "tie_word_embeddings": false
    })";
    Write(dir_ / "dup_norm" / "config.json", cfg);
    Write(dir_ / "dup_norm" / "model.safetensors",
          Shard({
              E("model.embed_tokens.weight", "F16", {10, 32}),
              E("model.norm.weight", "F16", {32}),
              E("lm_head.weight", "F16", {10, 32}),
              E("model.layers.0.input_layernorm.weight", "F16", {32}),
              E("model.layers.0.post_attention_layernorm.weight", "F16", {32}),
              E("model.layers.0.self_attn.q_proj.weight", "F16", {32, 32}),
              E("model.layers.0.self_attn.k_proj.weight", "F16", {16, 32}),
              E("model.layers.0.self_attn.v_proj.weight", "F16", {16, 32}),
              E("model.layers.0.self_attn.o_proj.weight", "F16", {32, 32}),
              E("model.layers.0.mlp.gate_proj.weight", "F16", {64, 32}),
              E("model.layers.0.mlp.up_proj.weight", "F16", {64, 32}),
              E("model.layers.0.mlp.down_proj.weight", "F16", {32, 64}),
          }));
    auto cp = ReadSafetensors(dir_ / "dup_norm");
    ASSERT_TRUE(cp.has_value()) << cp.error().ToString();
    ASSERT_FALSE(cp->tensors.empty());
    cp->tensors.push_back(cp->tensors.front());
    const auto pre = Normalize(std::move(*cp), {4ULL << 30U, 1ULL << 48U});
    ASSERT_FALSE(pre.has_value());
    EXPECT_EQ(pre.error().rule, Rule::kContainer);
    EXPECT_TRUE(pre.error().reason.contains("duplicate source tensor name")) << pre.error().reason;
  }
}

TEST_F(ImportSafetensorsFilesTest, MistralDualHfAndConsolidatedLayoutPrefersHf) {
  const auto model_dir = dir_ / "mistral_dual_layout";
  Write(model_dir / "config.json", R"({
    "model_type": "mistral",
    "architectures": ["MistralForCausalLM"],
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 16,
    "max_position_embeddings": 128,
    "rms_norm_eps": 1e-5
  })");
  Write(model_dir / "model-00001-of-00001.safetensors",
        Shard({E("model.embed_tokens.weight", "F16", {16, 32})}));
  Write(
      model_dir / "model.safetensors.index.json",
      R"({"metadata":{}, "weight_map":{"model.embed_tokens.weight":"model-00001-of-00001.safetensors"}})");
  // Sibling Mistral consolidated layout must not cause ambiguity when config.json + model* exist.
  Write(model_dir / "params.json", R"({"dim": 32, "n_layers": 1, "n_heads": 4, "n_kv_heads": 2})");
  Write(model_dir / "consolidated.safetensors",
        Shard({E("tok_embeddings.weight", "F16", {16, 32})}));

  auto cp = ReadSafetensors(model_dir);
  ASSERT_TRUE(cp.has_value()) << cp.error().ToString();
  EXPECT_EQ(cp->architecture, "mistral");
  ASSERT_NE(cp->FindTensor("model.embed_tokens.weight"), nullptr);
  EXPECT_EQ(cp->FindTensor("tok_embeddings.weight"), nullptr);
  ASSERT_FALSE(cp->files.empty());
  EXPECT_EQ(cp->files[0].name, "model-00001-of-00001.safetensors");
}

TEST_F(ImportSafetensorsFilesTest, Lfm2MoeModelTypeResolvesToLfm2MoeMapping) {
  const auto model_dir = dir_ / "lfm2_moe_hf";
  Write(model_dir / "config.json", R"({
    "model_type": "lfm2_moe",
    "architectures": ["Lfm2MoeForCausalLM"],
    "hidden_size": 64,
    "intermediate_size": 128,
    "moe_intermediate_size": 96,
    "num_hidden_layers": 2,
    "num_dense_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_experts": 2,
    "num_experts_per_tok": 1,
    "conv_L_cache": 3,
    "norm_eps": 1e-5,
    "max_position_embeddings": 128,
    "vocab_size": 16,
    "layer_types": ["conv", "full_attention"],
    "rope_parameters": {
      "rope_type": "default",
      "rope_theta": 1000000.0
    }
  })");
  std::vector<Entry> entries{
      E("model.embed_tokens.weight", "F16", {16, 64}),
      E("model.embedding_norm.weight", "F16", {64}),
      // Layer 0: shortconv + leading dense FFN
      E("model.layers.0.operator_norm.weight", "F16", {64}),
      E("model.layers.0.conv.in_proj.weight", "F16", {192, 64}),
      E("model.layers.0.conv.conv.weight", "F16", {64, 3}),
      E("model.layers.0.conv.out_proj.weight", "F16", {64, 64}),
      E("model.layers.0.ffn_norm.weight", "F16", {64}),
      E("model.layers.0.feed_forward.w1.weight", "F16", {128, 64}),
      E("model.layers.0.feed_forward.w3.weight", "F16", {128, 64}),
      E("model.layers.0.feed_forward.w2.weight", "F16", {64, 128}),
      // Layer 1: full attention + MoE FFN with w1/w2/w3 routed experts
      E("model.layers.1.operator_norm.weight", "F16", {64}),
      E("model.layers.1.self_attn.q_proj.weight", "F16", {64, 64}),
      E("model.layers.1.self_attn.k_proj.weight", "F16", {32, 64}),
      E("model.layers.1.self_attn.v_proj.weight", "F16", {32, 64}),
      E("model.layers.1.self_attn.o_proj.weight", "F16", {64, 64}),
      E("model.layers.1.self_attn.q_layernorm.weight", "F16", {16}),
      E("model.layers.1.self_attn.k_layernorm.weight", "F16", {16}),
      E("model.layers.1.ffn_norm.weight", "F16", {64}),
      E("model.layers.1.feed_forward.gate.weight", "F16", {2, 64}),
      E("model.layers.1.feed_forward.expert_bias", "F32", {2}),
      E("model.layers.1.feed_forward.experts.0.w1.weight", "F16", {96, 64}),
      E("model.layers.1.feed_forward.experts.0.w3.weight", "F16", {96, 64}),
      E("model.layers.1.feed_forward.experts.0.w2.weight", "F16", {64, 96}),
      E("model.layers.1.feed_forward.experts.1.w1.weight", "F16", {96, 64}),
      E("model.layers.1.feed_forward.experts.1.w3.weight", "F16", {96, 64}),
      E("model.layers.1.feed_forward.experts.1.w2.weight", "F16", {64, 96}),
  };
  Write(model_dir / "model.safetensors", Shard(entries));
  auto cp = ReadSafetensors(model_dir);
  ASSERT_TRUE(cp.has_value()) << cp.error().ToString();
  EXPECT_EQ(cp->architecture, "lfm2_moe");
  EXPECT_EQ(cp->container, "safetensors");
  const auto* mapping = spec::FindMapping(cp->architecture, cp->container);
  ASSERT_NE(mapping, nullptr);
  EXPECT_EQ(mapping->architecture, "lfm2moe");

  const auto pre = Normalize(std::move(*cp), {4ULL << 30U, 1ULL << 48U});
  ASSERT_TRUE(pre.has_value()) << pre.error().ToString();
  EXPECT_EQ(pre->canonical().architecture, "lfm2moe");
  ASSERT_EQ(pre->spec().stages.size(), 1U);
  ASSERT_EQ(pre->spec().stages[0].layers.size(), 2U);
  const auto valid = components::ValidateSpec(pre->spec(), pre->canonical().tensors);
  EXPECT_TRUE(valid.has_value()) << valid.error();
}

TEST_F(ImportSafetensorsFilesTest, AnchoredRegexGroupSuffixArrayFlatteningAndKokoroVoiceNaming) {
  // 1. G9 & R4-N5: Compressed-tensors ignore regex is anchored at index 0 (re.match) and matches
  // suffix after parenthesized group `(a|b)suffix`.
  {
    const std::string config = R"({
      "model_type": "llama",
      "quantization_config": {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "ignore": ["re:lm_head", "re:model\\.layers\\.0\\.mlp\\.(gate|up)_proj"],
        "config_groups": {
          "group_0": {
            "weights": {
              "num_bits": 4,
              "group_size": 32,
              "strategy": "group",
              "symmetric": true
            }
          }
        }
      }
    })";
    // "my_lm_head.weight" does NOT start with "lm_head", so if it had packed weights it wouldn't
    // match "re:lm_head". Meanwhile "model.layers.0.mlp.gate_proj.weight" matches `(gate|up)_proj`,
    // whereas "model.layers.0.mlp.gate_other.weight_packed" does NOT match `_proj` suffix!
    std::vector<Entry> entries{
        E("model.layers.0.mlp.gate_proj.weight", "F16", {64, 32}),
        E("model.layers.0.mlp.up_proj.weight", "F16", {64, 32}),
        E("model.layers.0.mlp.gate_other.weight_packed", "I32", {64, 4}),
        E("model.layers.0.mlp.gate_other.weight_scale", "F16", {64, 1}),
        E("model.layers.0.mlp.gate_other.weight_shape", "I64", {2}),
    };
    const auto cp = ParseSafetensors(Shard(entries), config);
    ASSERT_TRUE(cp.has_value()) << cp.error().ToString();
    const Tensor* go = cp->FindTensor("model.layers.0.mlp.gate_other.weight");
    ASSERT_NE(go, nullptr);
    EXPECT_EQ(go->format.encoding, Encoding::kAffine);
  }

  // 2. F2 & R4-N6: General scalar JSON array flattening in config.json (`key.0`, `key.1`, ...)
  {
    const std::string config = R"({
      "model_type": "nemotron_h",
      "time_step_limit": [0.0001, "Infinity"],
      "small_pair": [10, 20]
    })";
    const auto cp = ParseSafetensors(Shard({E("w", "F32", {2})}), config);
    ASSERT_TRUE(cp.has_value()) << cp.error().ToString();
    const MetaValue* t0 = cp->FindValue("time_step_limit.0");
    ASSERT_NE(t0, nullptr);
    EXPECT_NEAR(std::get<double>(*t0), 0.0001, 1e-9);
    const MetaValue* s0 = cp->FindValue("small_pair.0");
    const MetaValue* s1 = cp->FindValue("small_pair.1");
    ASSERT_NE(s0, nullptr);
    ASSERT_NE(s1, nullptr);
    EXPECT_EQ(std::get<std::int64_t>(*s0), 10);
    EXPECT_EQ(std::get<std::int64_t>(*s1), 20);
  }

  // 3. G10: Duplicate data.pkl in PyTorch zip is refused
  {
    const auto pkl = MakeSyntheticPickle("weight", {2}, "0", 2);
    std::vector<std::byte> data(8, std::byte{0});
    const auto zip = MakeSyntheticZip({
        {"a/data.pkl", pkl},
        {"b/data.pkl", pkl},
        {"a/data/0", data},
    });
    const auto res = ParsePytorchZip(zip);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().rule, Rule::kContainer);
    EXPECT_TRUE(res.error().reason.contains("multiple data.pkl")) << res.error().reason;
  }

  // 4. G16: Kokoro directory refuses multiple .pth files and preserves voice tensor names
  {
    const auto kokoro_dir = dir_ / "kokoro_test";
    const auto pkl = MakeSyntheticPickle("bert.weight", {2, 2}, "0", 4);
    std::vector<std::byte> data(16, std::byte{0});
    const auto model_zip = MakeSyntheticZip({
        {"archive/data.pkl", pkl},
        {"archive/data/0", data},
    });
    const auto voice_pkl = MakeSyntheticPickle("pack", {2, 2}, "0", 4);
    const auto voice_zip = MakeSyntheticZip({
        {"archive/data.pkl", voice_pkl},
        {"archive/data/0", data},
    });
    Write(kokoro_dir / "kokoro-v1_0.pth", model_zip);
    Write(kokoro_dir / "config.json", R"({"istftnet":{},"plbert":{},"dim_in":64})");
    Write(kokoro_dir / "voices" / "af_heart.pt", voice_zip);

    const auto ckpt = ReadSafetensors(kokoro_dir);
    ASSERT_TRUE(ckpt.has_value()) << ckpt.error().ToString();
    EXPECT_EQ(ckpt->architecture, "kokoro");
    EXPECT_NE(ckpt->FindTensor("voices.af_heart.pack"), nullptr);

    // Adding a second .pth file causes refusal
    Write(kokoro_dir / "extra.pth", model_zip);
    const auto multi = ReadSafetensors(kokoro_dir);
    ASSERT_FALSE(multi.has_value());
    EXPECT_EQ(multi.error().rule, Rule::kShards);
  }

  // 5. G9: Heterogeneous config_groups in compressed-tensors pack-quantized (different num_bits
  // and group_size routed by targets)
  {
    const std::string config = R"({
      "model_type": "llama",
      "quantization_config": {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "config_groups": {
          "group_attn": {
            "targets": ["re:.*\\.self_attn\\..*"],
            "weights": {
              "num_bits": 8,
              "group_size": 32,
              "strategy": "group",
              "symmetric": true
            }
          },
          "group_mlp": {
            "targets": ["Linear"],
            "weights": {
              "num_bits": 4,
              "group_size": 64,
              "strategy": "group",
              "symmetric": true
            }
          }
        }
      }
    })";
    // q_proj: 8-bit, group_size=32, K=64, N=32 -> pack=4, w=[32, 16], s=[32, 2]
    // gate_proj: 4-bit, group_size=64, K=64, N=32 -> pack=8, w=[32, 8], s=[32, 1]
    std::vector<Entry> entries{
        E("model.layers.0.self_attn.q_proj.weight_packed", "I32", {32, 16}),
        E("model.layers.0.self_attn.q_proj.weight_scale", "F16", {32, 2}),
        E("model.layers.0.mlp.gate_proj.weight_packed", "I32", {32, 8}),
        E("model.layers.0.mlp.gate_proj.weight_scale", "F16", {32, 1}),
    };
    const auto cp = ParseSafetensors(Shard(entries), config);
    ASSERT_TRUE(cp.has_value()) << cp.error().ToString();
    const Tensor* q = cp->FindTensor("model.layers.0.self_attn.q_proj.weight");
    const Tensor* g = cp->FindTensor("model.layers.0.mlp.gate_proj.weight");
    ASSERT_NE(q, nullptr);
    ASSERT_NE(g, nullptr);
    EXPECT_EQ(q->format.params.bits, 8U);
    EXPECT_EQ(q->format.params.group, 32U);
    EXPECT_EQ(g->format.params.bits, 4U);
    EXPECT_EQ(g->format.params.group, 64U);
  }
}

TEST(PytorchZipTest, KokoroDirectoryRejectsSymlinkEscapeAndMalformedConfig) {
  namespace fs = std::filesystem;
  const auto pkl = MakeSyntheticPickle("model.w", {2, 3}, "0", 6);
  std::vector<std::byte> data(6 * 4, std::byte{0});
  const auto zip = MakeSyntheticZip({{"archive/data.pkl", pkl}, {"archive/data/0", data}});

  std::string tmpl = (fs::temp_directory_path() / "llmp-kokoro-sec-XXXXXX").string();
  ASSERT_NE(mkdtemp(tmpl.data()), nullptr);
  const fs::path root = tmpl;
  struct Cleanup {
    fs::path p;
    ~Cleanup() {
      std::error_code ec;
      fs::remove_all(p, ec);
    }
  } cleanup{root};

  const fs::path dir = root / "kokoro";
  const fs::path outside = root / "outside.pt";
  ASSERT_TRUE(fs::create_directory(dir));
  ASSERT_TRUE(fs::create_directory(dir / "voices"));
  const auto write_bin = [](const fs::path& p, const std::vector<std::byte>& b) {
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
  };
  write_bin(dir / "kokoro-v1_0.pth", zip);
  write_bin(outside, zip);

  // 1. Malformed config.json fails closed (Rule::kConfig).
  {
    std::ofstream f(dir / "config.json");
    f << "{not valid json";
  }
  auto bad_cfg = ReadKokoroDirectory(dir);
  ASSERT_FALSE(bad_cfg.has_value());
  EXPECT_EQ(bad_cfg.error().rule, Rule::kConfig);

  // 2. Valid config.json + symlinked voices/escape.pt outside dir fails closed (Rule::kPath).
  {
    std::ofstream f(dir / "config.json");
    f << R"({"plbert":{"hidden_size":768},"istftnet":{"gen_istft_n_fft":20}})";
  }
  std::error_code ec;
  fs::create_symlink(outside, dir / "voices" / "escape.pt", ec);
  ASSERT_FALSE(ec) << ec.message();
  auto bad_link = ReadKokoroDirectory(dir);
  ASSERT_FALSE(bad_link.has_value());
  EXPECT_EQ(bad_link.error().rule, Rule::kEscape);
}

TEST(ImportTest, CompressedTensorsMixedPrecisionAndSharedFp8ScalarPleShards) {
  // 1. Kenwaylabs compressed-tensors mixed-precision: group_0 block-FP8 [128,128]
  //    with BF16 weight_scale, group_1 nvfp4-pack-quantized experts, plus
  //    128-shard-style F8_E4M3 PLE table with BF16 [1] ancestor weight_scale.
  const std::string mixed_cfg = R"({
    "quant_method": "compressed-tensors",
    "format": "mixed-precision",
    "ignore": ["lm_head"],
    "config_groups": {
      "group_0": {
        "format": "float-quantized",
        "input_activations": {"dynamic": true, "group_size": 128, "num_bits": 8, "strategy": "group", "symmetric": true, "type": "float"},
        "targets": [
          "re:.*self_attn\\.(q|k|v|o)_proj$",
          "re:.*linear_attn\\.(in_proj_qkv|in_proj_z|out_proj)$",
          "re:.*mlp\\.shared_expert\\.(gate|up|down)_proj$"
        ],
        "weights": {"block_structure": [128, 128], "dynamic": false, "num_bits": 8, "strategy": "block", "symmetric": true, "type": "float"}
      },
      "group_1": {
        "format": "nvfp4-pack-quantized",
        "input_activations": {"dynamic": "local", "group_size": 16, "num_bits": 4, "strategy": "tensor_group", "symmetric": true, "type": "float"},
        "targets": ["re:.*mlp\\.experts\\.\\d+\\.(gate|up|down)_proj$"],
        "weights": {"dynamic": false, "group_size": 16, "num_bits": 4, "strategy": "tensor_group", "symmetric": true, "type": "float"}
      }
    }
  })";
  const auto shard = Shard({
      E("model.language_model.layers.3.self_attn.q_proj.weight", "F8_E4M3", {256, 128}),
      E("model.language_model.layers.3.self_attn.q_proj.weight_scale", "BF16", {2, 1}),
      E("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_packed", "U8", {16, 32}),
      E("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale", "F8_E4M3", {16, 4}),
      E("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_global_scale", "F32", {1}),
      E("model.language_model.layers.0.mlp.experts.0.gate_proj.input_global_scale", "F32", {1}),
      E("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", "F8_E4M3",
        {64, 128}),
      E("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight", "F8_E4M3",
        {64, 128}),
      E("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale", "BF16",
        {1}),
  });
  const auto c = ParseSafetensors(
      shard, std::format(R"({{"model_type":"qwen4_moe","quantization_config":{}}})", mixed_cfg));
  ASSERT_TRUE(c.has_value()) << c.error().ToString();

  const Tensor& q_w = Named(*c, "model.language_model.layers.3.self_attn.q_proj.weight");
  EXPECT_EQ(q_w.format.encoding, Encoding::kFp8Scaled);
  EXPECT_EQ(q_w.part, PartRole::kCodes);
  EXPECT_EQ(q_w.format.params.block_rows, 128U);
  EXPECT_EQ(q_w.format.params.block_cols, 128U);
  EXPECT_TRUE(q_w.format.params.fp8_inputs);

  const Tensor& q_s = Named(*c, "model.language_model.layers.3.self_attn.q_proj.weight_scale");
  EXPECT_EQ(q_s.format.encoding, Encoding::kFp8Scaled);
  EXPECT_EQ(q_s.part, PartRole::kBlockScales);
  EXPECT_EQ(q_s.scalar_storage, Encoding::kBF16);

  const Tensor& e_w = Named(*c, "model.language_model.layers.0.mlp.experts.0.gate_proj.weight");
  EXPECT_EQ(e_w.format.encoding, Encoding::kNvfp4);
  EXPECT_EQ(e_w.part, PartRole::kCodes);
  EXPECT_TRUE(e_w.format.params.tensor_scale);

  const Tensor& e_s2 =
      Named(*c, "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2");
  EXPECT_EQ(e_s2.part, PartRole::kTensorScale);
  EXPECT_EQ(e_s2.scalar_fold, ScalarFold::kReciprocal);

  for (const char* sname :
       {"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight"}) {
    const Tensor& ple_w = Named(*c, sname);
    EXPECT_EQ(ple_w.format.encoding, Encoding::kFp8Scaled);
    EXPECT_EQ(ple_w.part, PartRole::kCodes);
    EXPECT_EQ(ple_w.format.params.block_rows, 64U);
    EXPECT_EQ(ple_w.format.params.block_cols, 128U);
  }
  const Tensor& ple_s =
      Named(*c, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale");
  EXPECT_EQ(ple_s.format.encoding, Encoding::kFp8Scaled);
  EXPECT_EQ(ple_s.part, PartRole::kBlockScales);
  EXPECT_EQ(ple_s.scalar_storage, Encoding::kBF16);

  // 2. Official HF fp8 block config with shared BF16 scalar PLE scale.
  const std::string fp8_cfg =
      R"({"quant_method":"fp8","weight_block_size":[128,128],"activation_scheme":"dynamic"})";
  const auto fp8_shard = Shard({
      E("model.language_model.layers.0.mlp.experts.0.gate_proj.weight", "F8_E4M3", {128, 128}),
      E("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv", "F32", {1, 1}),
      E("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", "F8_E4M3",
        {64, 128}),
      E("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale", "BF16",
        {1}),
  });
  const auto c_fp8 = ParseSafetensors(
      fp8_shard, std::format(R"({{"model_type":"qwen4_moe","quantization_config":{}}})", fp8_cfg));
  ASSERT_TRUE(c_fp8.has_value()) << c_fp8.error().ToString();
  EXPECT_EQ(Named(*c_fp8,
                  "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight")
                .format.encoding,
            Encoding::kFp8Scaled);
  EXPECT_EQ(
      Named(*c_fp8, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale")
          .part,
      PartRole::kBlockScales);
}

TEST(ImportGgufTest, Qwen4ExpFusedProjectionSplitValidatesOverflowAndConflicts) {
  // 1. Valid Q8_0 fused projection splits on exact row byte boundaries.
  const auto valid_file = Gguf("qwen4exp")
                              .U32("qwen4exp.ssm.group_count", 1)
                              .U32("qwen4exp.ssm.state_size", 2)
                              .U32("qwen4exp.ssm.inner_size", 3)
                              .Tensor("output.weight", kF32, {4, 2})
                              .Tensor("blk.0.ssm_a", kF32, {2})
                              .Tensor("blk.0.attn_qkv_gate.weight", kQ8_0, {64, 10})
                              .Build();
  const auto valid = ParseGguf(valid_file);
  ASSERT_TRUE(valid.has_value()) << valid.error().ToString();
  const Tensor& qkv = Named(*valid, "blk.0.attn_qkv.weight");
  const Tensor& gate = Named(*valid, "blk.0.attn_gate.weight");
  EXPECT_EQ(qkv.format.encoding, Encoding::kQ8_0);
  EXPECT_EQ(qkv.format.shape.ne[0], 64U);
  EXPECT_EQ(qkv.format.shape.ne[1], 7U);
  EXPECT_EQ(qkv.extent.bytes, 7U * 2U * 34U);
  EXPECT_EQ(gate.format.encoding, Encoding::kQ8_0);
  EXPECT_EQ(gate.format.shape.ne[0], 64U);
  EXPECT_EQ(gate.format.shape.ne[1], 3U);
  EXPECT_EQ(gate.extent.offset, qkv.extent.offset + qkv.extent.bytes);
  EXPECT_EQ(gate.extent.bytes, 3U * 2U * 34U);

  // 2. Overflow in 2 * k_heads * state_size must never wrap around to match ne[1].
  const auto overflow_file = Gguf("qwen4exp")
                                 .U64("qwen4exp.ssm.group_count", std::uint64_t{1} << 32U)
                                 .U64("qwen4exp.ssm.state_size", std::uint64_t{1} << 31U)
                                 .U64("qwen4exp.ssm.inner_size", 2U)
                                 .Tensor("blk.0.attn_qkv_gate.weight", kQ8_0, {32, 4})
                                 .Build();
  EXPECT_EQ(RuleOf(ParseGguf(overflow_file)), Rule::kContainer);

  // 3. Conflict with an existing split tensor is refused even alongside short SSO names.
  const auto conflict_file = Gguf("qwen4exp")
                                 .U32("qwen4exp.ssm.group_count", 1)
                                 .U32("qwen4exp.ssm.state_size", 2)
                                 .U32("qwen4exp.ssm.inner_size", 3)
                                 .Tensor("output.weight", kF32, {4, 2})
                                 .Tensor("blk.0.ssm_a", kF32, {2})
                                 .Tensor("blk.0.attn_gate.weight", kQ8_0, {64, 3})
                                 .Tensor("blk.0.attn_qkv_gate.weight", kQ8_0, {64, 10})
                                 .Build();
  EXPECT_EQ(RuleOf(ParseGguf(conflict_file)), Rule::kContainer);
}

TEST_F(ImportGgufFilesTest, ClaimsAndReadsGgufFileExtension) {
  const auto bytes = Gguf("inkling2_loop")
                         .U32("inkling2_loop.block_count", 24)
                         .Tensor("token_embd.weight", kF32, {4, 2})
                         .Build();
  const auto file = dir_ / "Inkling-2-Mini-UD-Q8_K_XL.gguf_file";
  Write(file, bytes);
  const auto c = ReadCheckpoint(file);
  ASSERT_TRUE(c.has_value()) << c.error().ToString();
  EXPECT_EQ(c->container, "gguf");
  EXPECT_EQ(c->architecture, "inkling2_loop");
  ASSERT_EQ(c->files.size(), 1U);
  EXPECT_EQ(c->files[0].name, "Inkling-2-Mini-UD-Q8_K_XL.gguf_file");
  ASSERT_EQ(c->tensors.size(), 1U);
  EXPECT_EQ(c->tensors[0].name, "token_embd.weight");

  // Split .gguf_file shards must pair siblings with the same .gguf_file extension.
  const auto s1 = dir_ / "split-00001-of-00002.gguf_file";
  const auto s2 = dir_ / "split-00002-of-00002.gguf_file";
  Write(s1, Gguf("inkling2_loop")
                .U16("split.no", 0)
                .U16("split.count", 2)
                .U32("inkling2_loop.block_count", 24)
                .Tensor("token_embd.weight", kF32, {4, 2})
                .Build());
  Write(s2, Gguf("inkling2_loop")
                .U16("split.no", 1)
                .U16("split.count", 2)
                .Tensor("output.weight", kF32, {4, 2})
                .Build());
  const auto split = ReadCheckpoint(s1);
  ASSERT_TRUE(split.has_value()) << split.error().ToString();
  ASSERT_EQ(split->files.size(), 2U);
  EXPECT_EQ(split->files[1].name, "split-00002-of-00002.gguf_file");

  // A dotfile literally named ".gguf_file" (empty stem) is not claimed as a GGUF.
  const auto dotfile = dir_ / ".gguf_file";
  Write(dotfile, bytes);
  const auto refused = ReadCheckpoint(dotfile);
  EXPECT_FALSE(refused.has_value());
}

TEST(ImportRealArchivesTest, Inkling2MiniGgufBothRevisionsNormalizeAndValidate) {
  struct Case {
    std::string_view path;
    std::string_view expected_arch;
  };
  const std::array<Case, 3> kCases = {{
      {"/mnt/llm/checkpoints/hf/unsloth/"
       "Inkling-2-Mini-GGUF@8078d149286eec7193795413b9e0643da6d11fa1/Mainline_Support/"
       "Inkling-2-Mini-UD-Q8_K_XL.gguf_file",
       "inkling2_loop"},
      {"/mnt/llm/checkpoints/hf/unsloth/"
       "Inkling-2-Mini-GGUF@ea0c79b2ecd73669e774c8519b79bfabfddbc027/"
       "Inkling-2-Mini-UD-Q8_K_XL.gguf",
       "inkling2"},
      {"/mnt/llm/checkpoints/hf/unsloth/"
       "Inkling-2-Mini-GGUF@ea0c79b2ecd73669e774c8519b79bfabfddbc027/"
       "Inkling-2-Mini-UD-Q4_K_XL.gguf",
       "inkling2"},
  }};
  for (const Case& item : kCases) {
    if (!std::filesystem::exists(item.path)) GTEST_SKIP() << "missing " << item.path;
    const auto c = ReadCheckpoint(item.path);
    ASSERT_TRUE(c.has_value()) << item.path << ": " << c.error().ToString();
    EXPECT_EQ(c->container, "gguf");
    EXPECT_EQ(c->architecture, item.expected_arch);
    const auto bound = NormalizationBound(*c);
    ASSERT_TRUE(bound.has_value()) << item.path << ": " << bound.error().ToString();
    const auto plan = Normalize(*c, {bound->metadata_bytes, bound->work_units});
    ASSERT_TRUE(plan.has_value()) << item.path << ": " << plan.error().ToString();
    EXPECT_EQ(plan->spec().stages.size(), 1U);
    EXPECT_EQ(plan->spec().stages[0].layers.size(), 48U);
    const auto valid = components::ValidateSpec(plan->spec(), plan->canonical().tensors,
                                                components::ValidationPurpose::kImport);
    ASSERT_TRUE(valid.has_value()) << item.path << ": " << valid.error();
  }
}

TEST(ImportRealArchivesTest, M310RealCheckpointsValidateMappingAndNormalize) {
  struct Case {
    std::string_view path;
    std::string_view expected_arch;
    std::size_t expected_layers;
    std::string_view target_path{};
  };
  const std::array<Case, 7> kCases = {{
      {"/mnt/llm/checkpoints/hf/LiquidAI/"
       "LFM2.5-8B-A1B-GGUF@49c14831707011e64d70b2ebd8462ba08d608434/LFM2.5-8B-A1B-Q8_0.gguf",
       "lfm2moe", 24U},
      {"/mnt/llm/checkpoints/hf/prism-ml/"
       "Ternary-Bonsai-27B-gguf@86e89f34c93201c3dfd5e5880fedb0022fc7e34d/"
       "Ternary-Bonsai-27B-dspark-Q4_1.gguf",
       "dspark", 6U,
       "/mnt/llm/checkpoints/hf/prism-ml/"
       "Ternary-Bonsai-27B-gguf@86e89f34c93201c3dfd5e5880fedb0022fc7e34d/"
       "Ternary-Bonsai-27B-Q2_0.gguf"},
      {"/mnt/llm/checkpoints/hf/openbmb/"
       "MiniCPM5-2B-GGUF@8ad02b786ab81e33d465e1c80562640c55ab2877/MiniCPM5-2B-Q8_0.gguf",
       "llama", 42U},
      {"/mnt/llm/checkpoints/hf/openbmb/"
       "MiniCPM5-15B-A2.5B-GGUF@9f0e57b2c67d789c4d746ea10090653fa37886c9/"
       "MiniCPM5-15B-A2.5B-Q8_0.gguf",
       "minicpm5_moe", 28U},
      {"/mnt/llm/checkpoints/hf/ibm-granite/"
       "granite-4.2-8b-GGUF@40810e10af3567962da08f06a982d795f4238bd5/granite-4.2-8b-Q8_0.gguf",
       "granite", 40U},
      {"/mnt/llm/checkpoints/hf/unsloth/"
       "Qwen3-0.6B-GGUF@50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q4_0.gguf",
       "qwen3", 28U},
      {"/mnt/llm/checkpoints/hf/bartowski/"
       "Qwen_Qwen3-8B-GGUF@0b69f75b7472688e6808490aa2b85efdb81b5ce7/Qwen_Qwen3-8B-Q4_0.gguf",
       "qwen3", 36U},
  }};
  for (const Case& item : kCases) {
    if (!std::filesystem::exists(item.path)) GTEST_SKIP() << "missing " << item.path;
    const auto c = ReadCheckpoint(item.path);
    ASSERT_TRUE(c.has_value()) << item.path << ": " << c.error().ToString();
    EXPECT_EQ(c->container, "gguf");
    EXPECT_EQ(c->architecture, item.expected_arch);
    const auto* mapping = spec::FindMapping(c->architecture, c->container);
    ASSERT_NE(mapping, nullptr) << item.path << ": missing mapping for " << c->architecture;
    const auto map_valid = ValidateImportMapping(*mapping, c->container);
    ASSERT_TRUE(map_valid.has_value()) << item.path << ": " << map_valid.error().ToString();
    const auto bound = NormalizationBound(*c);
    ASSERT_TRUE(bound.has_value()) << item.path << ": " << bound.error().ToString();
    if (item.target_path.empty()) {
      const auto plan = Normalize(*c, {bound->metadata_bytes, bound->work_units});
      ASSERT_TRUE(plan.has_value()) << item.path << ": " << plan.error().ToString();
      ASSERT_EQ(plan->spec().stages.size(), 1U);
      EXPECT_EQ(plan->spec().stages[0].layers.size(), item.expected_layers);
      const auto valid = components::ValidateSpec(plan->spec(), plan->canonical().tensors,
                                                  components::ValidationPurpose::kImport);
      ASSERT_TRUE(valid.has_value()) << item.path << ": " << valid.error();
    } else {
      if (!std::filesystem::exists(item.target_path))
        GTEST_SKIP() << "missing " << item.target_path;
      const auto tc = ReadCheckpoint(item.target_path);
      ASSERT_TRUE(tc.has_value()) << item.target_path << ": " << tc.error().ToString();
      const auto tbound = NormalizationBound(*tc);
      ASSERT_TRUE(tbound.has_value()) << item.target_path << ": " << tbound.error().ToString();
      const auto tplan = Normalize(*tc, {tbound->metadata_bytes, tbound->work_units});
      ASSERT_TRUE(tplan.has_value()) << item.target_path << ": " << tplan.error().ToString();
      const auto* tmap = spec::FindMapping(tc->architecture, tc->container);
      ASSERT_NE(tmap, nullptr);
      NormalizationTarget target{
          .mapping = tmap, .model = tplan->spec(), .source = tplan->canonical()};
      const auto plan = Normalize(*c, {bound->metadata_bytes, bound->work_units}, &target);
      ASSERT_TRUE(plan.has_value()) << item.path << ": " << plan.error().ToString();
      ASSERT_EQ(plan->spec().stages.size(), 2U);
      const auto& ds = plan->spec().stages.back();
      EXPECT_EQ(ds.layers.size(), item.expected_layers);
      ASSERT_TRUE(ds.drafting.has_value());
      const auto* blk = std::get_if<spec::BlockDraft>(&*ds.drafting);
      ASSERT_NE(blk, nullptr);
      EXPECT_EQ(blk->max_proposals, 4U);
      EXPECT_EQ(blk->fill_token, 248319);
    }
  }
}

TEST_F(ImportSafetensorsFilesTest, Qwen3DenseImportsTiedAndUntiedWithExplicitHeadDim) {
  constexpr NormalizationLimits kFunded{std::uint64_t{2} << 30U, std::uint64_t{1} << 45U};
  // Explicit head_dim=8 with hidden_size=8, num_attention_heads=2 (2*8=16 != 8).
  const auto make_entries = [](bool with_lm_head) {
    std::vector<Entry> entries{
        E("model.embed_tokens.weight", "BF16", {10, 8}),
        E("model.norm.weight", "BF16", {8}),
        E("model.layers.0.input_layernorm.weight", "BF16", {8}),
        E("model.layers.0.post_attention_layernorm.weight", "BF16", {8}),
        E("model.layers.0.self_attn.q_proj.weight", "BF16", {16, 8}),
        E("model.layers.0.self_attn.k_proj.weight", "BF16", {8, 8}),
        E("model.layers.0.self_attn.v_proj.weight", "BF16", {8, 8}),
        E("model.layers.0.self_attn.o_proj.weight", "BF16", {8, 16}),
        E("model.layers.0.self_attn.q_norm.weight", "BF16", {8}),
        E("model.layers.0.self_attn.k_norm.weight", "BF16", {8}),
        E("model.layers.0.mlp.gate_proj.weight", "BF16", {16, 8}),
        E("model.layers.0.mlp.up_proj.weight", "BF16", {16, 8}),
        E("model.layers.0.mlp.down_proj.weight", "BF16", {8, 16}),
    };
    if (with_lm_head) entries.push_back(E("lm_head.weight", "BF16", {10, 8}));
    return entries;
  };
  const auto make_config = [](bool tied) {
    return std::format(
        R"({{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3",
            "hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,
            "num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,
            "max_position_embeddings":40960,"rms_norm_eps":0.000001,"rope_theta":1000000,
            "hidden_act":"silu","attention_bias":false,"attention_dropout":0.0,
            "use_sliding_window":false,"sliding_window":null,"max_window_layers":1,
            "rope_scaling":null,"bos_token_id":1,"eos_token_id":2,"vocab_size":10,
            "tie_word_embeddings":{},"use_cache":true,"torch_dtype":"bfloat16",
            "transformers_version":"4.51.0"}})",
        tied ? "true" : "false");
  };
  const auto run = [&](bool tied, bool with_lm_head) {
    Write(dir_ / "config.json", make_config(tied));
    Write(dir_ / "model.safetensors", Shard(make_entries(with_lm_head)));
    auto cp = ReadSafetensors(dir_);
    EXPECT_TRUE(cp) << Failed(cp, &Error::ToString).value_or("");
    if (!cp) return std::expected<NormalizedPlan, Error>(std::unexpected(Error{}));
    return Normalize(std::move(*cp), kFunded);
  };

  // Tied without lm_head.weight -> falls back to token_embd.weight.
  {
    auto plan = run(true, false);
    ASSERT_TRUE(plan) << Failed(plan, &Error::ToString).value_or("");
    EXPECT_EQ(plan->spec().stages[0].heads.output->weights[0].tensor, "token_embd.weight");
    const auto valid = components::ValidateSpec(plan->spec(), plan->canonical().tensors,
                                                components::ValidationPurpose::kImport);
    EXPECT_TRUE(valid.has_value()) << valid.error();
  }
  // Tied with duplicate lm_head.weight (Qwen3-0.6B / 1.7B HF checkpoints).
  {
    auto plan = run(true, true);
    ASSERT_TRUE(plan) << Failed(plan, &Error::ToString).value_or("");
    EXPECT_EQ(plan->spec().stages[0].heads.output->weights[0].tensor, "output.weight");
    const auto valid = components::ValidateSpec(plan->spec(), plan->canonical().tensors,
                                                components::ValidationPurpose::kImport);
    EXPECT_TRUE(valid.has_value()) << valid.error();
  }
  // Untied with lm_head.weight (Qwen3-8B HF checkpoint).
  {
    auto plan = run(false, true);
    ASSERT_TRUE(plan) << Failed(plan, &Error::ToString).value_or("");
    EXPECT_EQ(plan->spec().stages[0].heads.output->weights[0].tensor, "output.weight");
    const auto valid = components::ValidateSpec(plan->spec(), plan->canonical().tensors,
                                                components::ValidationPurpose::kImport);
    EXPECT_TRUE(valid.has_value()) << valid.error();
  }
  // Untied without lm_head.weight -> refused.
  {
    auto plan = run(false, false);
    EXPECT_FALSE(plan.has_value());
  }
}

}  // namespace
}  // namespace llmp::import
