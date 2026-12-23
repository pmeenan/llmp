// SPDX-FileCopyrightText: 2026 TensorFold contributors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "import/readers/tfq6.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <limits>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/sha256.h"
#include "base/xxhash64.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "format/tfq6.h"
#include "import/checkpoint.h"
#include "import/error.h"
#include "import/files.h"
#include "import/reader.h"
#include "import/readers/safetensors.h"

namespace llmp::import {
namespace {

using format::Encoding;
using format::Layout;
using format::PartRole;

constexpr std::size_t kMaxTfp6Tensors = 65536U;
constexpr std::size_t kStreamChunkBytes = std::size_t{1} << 20U;  // 1 MiB bounded read buffer

std::unexpected<Error> Fail(Rule rule, std::string_view reason, std::uint64_t item = kNoItem,
                            ItemKind kind = ItemKind::kNone) {
  return std::unexpected(Error{.rule = rule,
                               .reason = reason,
                               .kind = item == kNoItem ? ItemKind::kNone : kind,
                               .item = item});
}

std::uint16_t ReadLe16(const std::byte* p) noexcept {
  std::uint16_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

std::uint32_t ReadLe32(const std::byte* p) noexcept {
  std::uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

std::uint64_t ReadLe64(const std::byte* p) noexcept {
  std::uint64_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

float ReadLeF32(const std::byte* p) noexcept {
  float v = 0.0F;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

bool CheckRange(std::uint64_t off, std::uint64_t len, std::uint64_t limit) noexcept {
  return off <= limit && len <= (limit - off);
}

bool MulChecked(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
  return !__builtin_mul_overflow(a, b, &out);
}

bool AddChecked(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
  return !__builtin_add_overflow(a, b, &out);
}

std::expected<Tfp6HeaderView, Error> ParseHeader(std::span<const std::byte> bytes,
                                                 std::uint64_t file_bytes) {
  if (bytes.size() < format::kTfq6HeaderBytes || file_bytes < format::kTfq6HeaderBytes ||
      (file_bytes % format::kTfq6Align16k) != 0U) {
    return Fail(Rule::kContainer, "TFP6 file smaller than header or not 16 KiB aligned");
  }
  const std::byte* p = bytes.data();
  Tfp6HeaderView h{
      .magic = ReadLe32(p + 0U),
      .version = ReadLe32(p + 4U),
      .num_tensors = ReadLe32(p + 8U),
      .flags = ReadLe32(p + 12U),
      .off_meta = ReadLe64(p + 16U),
      .off_scales = ReadLe64(p + 24U),
      .off_su_sv = ReadLe64(p + 32U),
      .off_weights = ReadLe64(p + 40U),
      .total_scale_halfs = ReadLe64(p + 48U),
      .total_weight_words = ReadLe64(p + 56U),
  };
  if (h.magic != format::kTfq6Magic) {
    return Fail(Rule::kContainer, "TFP6 bad magic");
  }
  if (h.version != format::kTfq6Version) {
    return Fail(Rule::kUnsupported, "TFP6 unsupported version (expected 6)");
  }
  if ((h.flags & ~format::kTfq6ValidHdrFlags) != 0U) {
    return Fail(Rule::kContainer, "TFP6 unknown header flags");
  }
  if (h.num_tensors > kMaxTfp6Tensors) {
    return Fail(Rule::kBounds, "TFP6 tensor count exceeds reader cap");
  }
  if ((h.off_scales % format::kTfq6Align16k) != 0U || (h.off_su_sv % format::kTfq6Align16k) != 0U ||
      (h.off_weights % format::kTfq6Align16k) != 0U) {
    return Fail(Rule::kContainer, "TFP6 section offsets must be 16 KiB aligned");
  }
  std::uint64_t meta_bytes = 0;
  std::uint64_t sc_bytes = 0;
  std::uint64_t w_bytes = 0;
  if (!MulChecked(h.num_tensors, format::kTfq6TensorMetaBytes, meta_bytes) ||
      !MulChecked(h.total_scale_halfs, 2ULL, sc_bytes) ||
      !MulChecked(h.total_weight_words, 4ULL, w_bytes)) {
    return Fail(Rule::kBounds, "TFP6 header size overflow");
  }
  if (h.off_meta < format::kTfq6HeaderBytes || !CheckRange(h.off_meta, meta_bytes, h.off_scales) ||
      !CheckRange(h.off_scales, sc_bytes, h.off_su_sv) || h.off_su_sv > h.off_weights ||
      !CheckRange(h.off_weights, w_bytes, file_bytes)) {
    return Fail(Rule::kBounds, "TFP6 section ranges out of bounds or overlapping");
  }
  return h;
}

std::expected<Tfp6TensorInfo, Error> ParseOneMeta(const std::byte* m, std::uint64_t item,
                                                  const Tfp6HeaderView& h,
                                                  std::uint64_t susv_cap_halfs,
                                                  std::uint64_t& max_susv_end) {
  std::size_t nul = 0;
  while (nul < 56U && std::to_integer<std::uint8_t>(m[nul]) != 0U) ++nul;
  if (nul == 0U || nul >= 56U) {
    return Fail(Rule::kContainer, "TFP6 tensor name empty or missing NUL terminator", item,
                ItemKind::kTensor);
  }
  for (std::size_t i = 0; i < nul; ++i) {
    const auto ch = std::to_integer<std::uint8_t>(m[i]);
    if (ch < 0x20U || ch == 0x7FU) {
      return Fail(Rule::kContainer, "TFP6 tensor name contains control character", item,
                  ItemKind::kTensor);
    }
  }
  const std::string_view name_view(reinterpret_cast<const char*>(m), nul);
  if (base::json::FirstInvalidUtf8(name_view).has_value()) {
    return Fail(Rule::kContainer, "TFP6 tensor name is not valid UTF-8", item, ItemKind::kTensor);
  }
  Tfp6TensorInfo info;
  info.name.assign(name_view);
  info.r = ReadLe32(m + 56U);
  info.c = ReadLe32(m + 60U);
  info.orig_r = ReadLe32(m + 64U);
  info.orig_c = ReadLe32(m + 68U);
  info.rate_x2 = ReadLe32(m + 72U);
  info.flags = ReadLe32(m + 76U);
  info.sc_off = ReadLe32(m + 80U);
  info.su_off = ReadLe32(m + 84U);
  info.sv_off = ReadLe32(m + 88U);
  info.snr_db = ReadLeF32(m + 92U);
  info.word_off = ReadLe64(m + 96U);
  info.word_count = ReadLe64(m + 104U);
  info.weight_xxh64 = ReadLe64(m + 112U);
  info.block_meta_off = ReadLe64(m + 120U);

  if ((info.flags & ~format::kTfq6ValidMetaFlags) != 0U || !std::isfinite(info.snr_db)) {
    return Fail(Rule::kContainer, "TFP6 invalid tensor flags or non-finite snr_db", item,
                ItemKind::kTensor);
  }
  if (info.r == 0U || info.c == 0U || (info.r % 128U) != 0U || (info.c % 128U) != 0U) {
    return Fail(Rule::kContainer, "TFP6 tensor dimensions must be positive multiples of 128", item,
                ItemKind::kTensor);
  }
  if (info.orig_r != 0U && (info.orig_r > info.r || (info.r - info.orig_r) >= 128U)) {
    return Fail(Rule::kContainer, "TFP6 invalid orig_r", item, ItemKind::kTensor);
  }
  if (info.orig_c != 0U && (info.orig_c > info.c || (info.c - info.orig_c) >= 128U)) {
    return Fail(Rule::kContainer, "TFP6 invalid orig_c", item, ItemKind::kTensor);
  }
  const auto n_sc = format::Tfq6MatScales(info.r, info.c);
  if (!n_sc || !CheckRange(info.sc_off, *n_sc, h.total_scale_halfs) ||
      !CheckRange(info.word_off, info.word_count, h.total_weight_words)) {
    return Fail(Rule::kBounds, "TFP6 tensor scale or weight range out of bounds", item);
  }
  std::uint64_t off_bytes = 0;
  if (!MulChecked(info.word_off, 4ULL, off_bytes) ||
      !AddChecked(h.off_weights, off_bytes, info.codes_file_offset) ||
      !MulChecked(info.word_count, 4ULL, info.codes_bytes)) {
    return Fail(Rule::kBounds, "TFP6 weight byte offset overflow", item);
  }
  if (!MulChecked(info.sc_off, 2ULL, off_bytes) ||
      !AddChecked(h.off_scales, off_bytes, info.scales_file_offset) ||
      !MulChecked(*n_sc, 2ULL, info.scales_bytes)) {
    return Fail(Rule::kBounds, "TFP6 scale byte offset overflow", item);
  }

  if ((info.flags & format::kTfq6FlagHasSu) != 0U) {
    if (info.su_off == format::kTfq6NoVec || (info.su_off % 4U) != 0U ||
        !CheckRange(info.su_off, info.c, susv_cap_halfs)) {
      return Fail(Rule::kBounds, "TFP6 invalid su_off or unaligned vector start", item);
    }
    std::uint64_t end_off = 0;
    if (!MulChecked(info.su_off, 2ULL, off_bytes) ||
        !AddChecked(h.off_su_sv, off_bytes, info.su_file_offset) ||
        !MulChecked(info.c, 2ULL, info.su_bytes) ||
        !AddChecked(info.su_file_offset, info.su_bytes, end_off)) {
      return Fail(Rule::kBounds, "TFP6 su offset overflow", item);
    }
    max_susv_end = std::max(max_susv_end, end_off);
  }
  if ((info.flags & format::kTfq6FlagHasSv) != 0U) {
    if (info.sv_off == format::kTfq6NoVec || (info.sv_off % 4U) != 0U ||
        !CheckRange(info.sv_off, info.r, susv_cap_halfs)) {
      return Fail(Rule::kBounds, "TFP6 invalid sv_off or unaligned vector start", item);
    }
    std::uint64_t end_off = 0;
    if (!MulChecked(info.sv_off, 2ULL, off_bytes) ||
        !AddChecked(h.off_su_sv, off_bytes, info.sv_file_offset) ||
        !MulChecked(info.r, 2ULL, info.sv_bytes) ||
        !AddChecked(info.sv_file_offset, info.sv_bytes, end_off)) {
      return Fail(Rule::kBounds, "TFP6 sv offset overflow", item);
    }
    max_susv_end = std::max(max_susv_end, end_off);
  }
  return info;
}

std::expected<void, Error> ValidateRowblkMetaBytes(Tfp6TensorInfo& info,
                                                   std::span<const std::byte> bm,
                                                   std::uint64_t item) {
  const std::uint32_t nbr = info.r / 128U;
  const std::uint64_t nbc = info.c / 128U;
  const auto offs_pos = static_cast<std::size_t>(format::Tfq6AlignUp8(nbr));
  for (std::size_t i = nbr; i < offs_pos; ++i) {
    if (std::to_integer<std::uint8_t>(bm[i]) != 0U) {
      return Fail(Rule::kContainer, "TFP6 non-zero padding in rowblk metadata", item,
                  ItemKind::kTensor);
    }
  }
  const std::uint64_t off0 = ReadLe64(bm.data() + offs_pos);
  if (off0 != 0ULL) {
    return Fail(Rule::kContainer, "TFP6 rowblk word_offs[0] must be 0", item, ItemKind::kTensor);
  }
  info.rowblk_rates.resize(nbr);
  info.rowblk_word_offs.resize(static_cast<std::size_t>(nbr) + 1U);
  info.rowblk_word_offs[0] = 0ULL;
  std::uint64_t cur = 0;
  for (std::uint32_t br = 0; br < nbr; ++br) {
    const auto r2 = std::to_integer<std::uint8_t>(bm[br]);
    if (!format::Tfq6ValidRateX2(r2)) {
      return Fail(Rule::kQuantization, "TFP6 invalid per-rowblk rate_x2", item, ItemKind::kTensor);
    }
    std::uint64_t step = 0;
    if (!MulChecked(nbc, 256ULL * r2, step) || !AddChecked(cur, step, cur)) {
      return Fail(Rule::kBounds, "TFP6 rowblk word offset overflow", item, ItemKind::kTensor);
    }
    const std::uint64_t next_off =
        ReadLe64(bm.data() + offs_pos + ((static_cast<std::size_t>(br) + 1U) * 8U));
    if (next_off != cur) {
      return Fail(Rule::kContainer, "TFP6 rowblk word offset mismatch", item, ItemKind::kTensor);
    }
    info.rowblk_rates[br] = r2;
    info.rowblk_word_offs[static_cast<std::size_t>(br) + 1U] = cur;
  }
  if (cur != info.word_count) {
    return Fail(Rule::kContainer, "TFP6 rowblk total words mismatch", item, ItemKind::kTensor);
  }
  return {};
}

std::expected<void, Error> CheckFiniteF16Span(std::span<const std::byte> bytes,
                                              std::string_view what, std::uint64_t item) {
  for (std::size_t i = 0; i < bytes.size(); i += 2U) {
    if (!format::Tfq6F16IsFinite(ReadLe16(bytes.data() + i))) {
      return Fail(Rule::kQuantization, what, item, ItemKind::kTensor);
    }
  }
  return {};
}

std::expected<void, Error> ReadExactAt(const OpenFile& file, std::uint64_t offset,
                                       std::span<std::byte> dst, std::uint64_t item) {
  return ReadExactly(file.fd.get(), offset, dst, item);
}

std::expected<void, Error> CheckImportableShard(const Tfp6ParsedShard& shard,
                                                std::size_t existing_tensors) {
  std::size_t added = 0;
  for (const auto& ti : shard.tensors) {
    if ((ti.flags & format::kTfq6FlagPerRowblkRate) != 0U) {
      return Fail(Rule::kUnsupported,
                  "TFP6 per-row-block mixed rate tensors are validated but not yet importable");
    }
    constexpr std::uint32_t kBothSigns = format::kTfq6FlagHasSu | format::kTfq6FlagHasSv;
    if ((ti.flags & kBothSigns) != kBothSigns) {
      return Fail(Rule::kUnsupported,
                  "TFP6 tensors missing su or sv sign vectors are validated but not yet "
                  "importable");
    }
    if (added > kMaxTensors - 4U) {
      return Fail(Rule::kBounds, "TFP6 tensor count exceeds checkpoint cap");
    }
    added += 4U;
  }
  if (existing_tensors > kMaxTensors || added > kMaxTensors - existing_tensors) {
    return Fail(Rule::kBounds, "checkpoint exceeds maximum tensor count");
  }
  return {};
}

ParsedPrefix HashPrefixBytes(std::span<const std::byte> bytes) {
  base::Sha256 hasher;
  hasher.Update(bytes);
  return ParsedPrefix{.bytes = static_cast<std::uint64_t>(bytes.size()), .sha256 = hasher.Finish()};
}

bool ParseUintDigits(std::string_view text, std::uint32_t& out) {
  if (text.empty()) return false;
  for (char ch : text) {
    if (ch < '0' || ch > '9') return false;
  }
  std::uint32_t val = 0;
  const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), val);
  if (ec != std::errc{} || ptr != text.data() + text.size()) return false;
  out = val;
  return true;
}

// Normalizes TensorFold TFQ6 MoE shard names (`moe_L00` + `e000.gate`) into
// the canonical DeepSeek-V4.1 expert alias (`layers.0.ffn.experts.0.w1.weight`)
// while leaving synthetic/non-MoE fixture names untouched.
std::string CanonicalTfq6TensorName(std::string_view prefix, std::string_view name) {
  if (prefix.starts_with("moe_L") && name.starts_with('e')) {
    std::uint32_t layer = 0;
    const auto dot = name.find('.');
    std::uint32_t expert = 0;
    if (dot != std::string_view::npos && ParseUintDigits(prefix.substr(5), layer) &&
        ParseUintDigits(name.substr(1, dot - 1), expert)) {
      const std::string_view proj = name.substr(dot + 1);
      if (proj == "gate") return std::format("layers.{}.ffn.experts.{}.w1.weight", layer, expert);
      if (proj == "up") return std::format("layers.{}.ffn.experts.{}.w3.weight", layer, expert);
      if (proj == "down") return std::format("layers.{}.ffn.experts.{}.w2.weight", layer, expert);
    }
  }
  return prefix.empty() ? std::string(name) : std::format("{}.{}", prefix, name);
}

void AppendShardTensors(const Tfp6ParsedShard& shard, std::uint32_t file_index,
                        std::string_view prefix, Checkpoint& out) {
  const bool hdr_a8 = (shard.header.flags & format::kTfq6FlagA8Hadamard) != 0U;
  for (const Tfp6TensorInfo& ti : shard.tensors) {
    // Mixed per-rowblk rate tensors are validated above but represented at
    // container level by their primary rate; refuse silent flattening until
    // variable-rowblk runtime dispatch exists.
    const std::uint8_t rate = static_cast<std::uint8_t>(ti.rate_x2);
    format::TensorFormat fmt{
        .encoding = Encoding::kTfq6,
        .params = {.tfq6_rate_x2 = rate,
                   .tfq6_a8 = hdr_a8 || ((ti.flags & format::kTfq6FlagA8Hadamard) != 0U)},
        .layout = Layout::kTfq6Tiles,
        .stacked = 1,
        .shape = {.ne = {ti.c, ti.r, 1, 1}, .rank = 2},
    };
    const std::string base_name = CanonicalTfq6TensorName(prefix, ti.name);
    const std::string stem =
        base_name.ends_with(".weight") ? base_name.substr(0, base_name.size() - 7) : base_name;
    const auto push_part = [&](PartRole role, std::uint64_t off, std::uint64_t bytes) {
      std::string part_name = base_name;
      switch (role) {
        case PartRole::kCodes:
          part_name = base_name;
          break;
        case PartRole::kBlockScales:
          part_name = stem + ".tfq6_scales";
          break;
        case PartRole::kInputSigns:
          part_name = stem + ".su";
          break;
        case PartRole::kOutputSigns:
          part_name = stem + ".sv";
          break;
        default:
          break;
      }
      out.tensors.push_back(Tensor{
          .name = std::move(part_name),
          .format = fmt,
          .part = role,
          .extent = {.file = file_index, .offset = off, .bytes = bytes},
      });
    };
    push_part(PartRole::kCodes, ti.codes_file_offset, ti.codes_bytes);
    push_part(PartRole::kBlockScales, ti.scales_file_offset, ti.scales_bytes);
    if ((ti.flags & format::kTfq6FlagHasSu) != 0U) {
      push_part(PartRole::kInputSigns, ti.su_file_offset, ti.su_bytes);
    }
    if ((ti.flags & format::kTfq6FlagHasSv) != 0U) {
      push_part(PartRole::kOutputSigns, ti.sv_file_offset, ti.sv_bytes);
    }
  }
}

bool HasTfq6Files(const std::filesystem::path& dir) {
  std::error_code ec;
  if (std::filesystem::exists(dir / "tfq6_manifest.json", ec)) return true;
  ec.clear();
  for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
    const auto name = it->path().filename().string();
    if (name.starts_with("moe_L") && name.ends_with(".tffp6")) return true;
  }
  return false;
}

std::string FileStem(const std::filesystem::path& p) { return p.stem().string(); }

std::expected<Tfp6ParsedShard, Error> ValidateTfp6OpenFile(const OpenFile& file,
                                                           bool verify_checksums,
                                                           std::size_t max_threads);

}  // namespace

bool ClaimsTfq6(const std::filesystem::path& path) {
  std::error_code ec;
  if (std::filesystem::is_directory(path, ec)) return HasTfq6Files(path);
  return path.extension() == ".tffp6";
}

std::expected<Tfp6ParsedShard, Error> ValidateTfp6Shard(std::span<const std::byte> bytes,
                                                        bool verify_checksums) {
  auto hdr = ParseHeader(bytes, bytes.size());
  if (!hdr) return std::unexpected(hdr.error());
  const Tfp6HeaderView h = *hdr;
  const std::uint64_t susv_cap_halfs = (h.off_weights - h.off_su_sv) / 2ULL;

  Tfp6ParsedShard out;
  out.header = h;
  out.file_bytes = bytes.size();
  out.parsed = HashPrefixBytes(bytes.subspan(0U, static_cast<std::size_t>(h.off_weights)));
  out.tensors.reserve(h.num_tensors);

  std::set<std::string> seen_names;
  std::uint64_t max_susv_end = h.off_su_sv;
  for (std::uint32_t i = 0; i < h.num_tensors; ++i) {
    const std::byte* mp =
        bytes.data() + static_cast<std::size_t>(h.off_meta) + (i * format::kTfq6TensorMetaBytes);
    auto ti = ParseOneMeta(mp, i, h, susv_cap_halfs, max_susv_end);
    if (!ti) return std::unexpected(ti.error());
    if (!seen_names.insert(ti->name).second) {
      return Fail(Rule::kContainer, "TFP6 duplicate tensor name", i, ItemKind::kTensor);
    }
    if ((ti->flags & format::kTfq6FlagHasSu) != 0U) {
      auto ok = CheckFiniteF16Span(bytes.subspan(static_cast<std::size_t>(ti->su_file_offset),
                                                 static_cast<std::size_t>(ti->su_bytes)),
                                   "TFP6 non-finite FP16 in su vector", i);
      if (!ok) return std::unexpected(ok.error());
    }
    if ((ti->flags & format::kTfq6FlagHasSv) != 0U) {
      auto ok = CheckFiniteF16Span(bytes.subspan(static_cast<std::size_t>(ti->sv_file_offset),
                                                 static_cast<std::size_t>(ti->sv_bytes)),
                                   "TFP6 non-finite FP16 in sv vector", i);
      if (!ok) return std::unexpected(ok.error());
    }
    out.tensors.push_back(std::move(*ti));
  }

  for (std::uint32_t i = 0; i < h.num_tensors; ++i) {
    Tfp6TensorInfo& ti = out.tensors[i];
    auto ok = CheckFiniteF16Span(bytes.subspan(static_cast<std::size_t>(ti.scales_file_offset),
                                               static_cast<std::size_t>(ti.scales_bytes)),
                                 "TFP6 non-finite FP16 in block scales", i);
    if (!ok) return std::unexpected(ok.error());

    const bool is_mixed = (ti.flags & format::kTfq6FlagPerRowblkRate) != 0U;
    if (!is_mixed) {
      if (!format::Tfq6ValidRateX2(ti.rate_x2) || ti.block_meta_off != 0ULL) {
        return Fail(Rule::kQuantization,
                    "TFP6 invalid uniform tensor rate or unexpected block_meta_off", i,
                    ItemKind::kTensor);
      }
      const auto expect_words = format::Tfq6TensorU32Words(ti.r, ti.c, ti.rate_x2);
      if (!expect_words || ti.word_count != *expect_words) {
        return Fail(Rule::kContainer, "TFP6 uniform tensor word_count mismatch", i,
                    ItemKind::kTensor);
      }
    } else {
      const auto bm_len = format::Tfq6RowblkMetaBytes(ti.r / 128U);
      if (ti.rate_x2 != 0U || ti.block_meta_off == 0ULL || (ti.block_meta_off & 7ULL) != 0ULL ||
          ti.block_meta_off < max_susv_end || !bm_len ||
          !CheckRange(ti.block_meta_off, *bm_len, h.off_weights)) {
        return Fail(Rule::kBounds, "TFP6 invalid rowblk metadata range", i);
      }
      auto bm_ok =
          ValidateRowblkMetaBytes(ti,
                                  bytes.subspan(static_cast<std::size_t>(ti.block_meta_off),
                                                static_cast<std::size_t>(*bm_len)),
                                  i);
      if (!bm_ok) return std::unexpected(bm_ok.error());
    }

    if (verify_checksums) {
      const std::uint64_t got_hash =
          base::Xxh64Sum(bytes.subspan(static_cast<std::size_t>(ti.codes_file_offset),
                                       static_cast<std::size_t>(ti.codes_bytes)),
                         0ULL);
      if (got_hash != ti.weight_xxh64) {
        return Fail(Rule::kContainer, "TFP6 weight XXH64 checksum mismatch", i, ItemKind::kTensor);
      }
    }
  }
  return out;
}

std::expected<Tfp6ParsedShard, Error> ValidateTfp6File(const std::filesystem::path& path,
                                                       bool verify_checksums,
                                                       std::size_t max_threads) {
  auto opened = OpenCheckpointFile(path, kNoItem);
  if (!opened) return std::unexpected(opened.error());
  return ValidateTfp6OpenFile(*opened, verify_checksums, max_threads);
}

namespace {

std::expected<Tfp6ParsedShard, Error> ValidateTfp6OpenFile(const OpenFile& file,
                                                           bool verify_checksums,
                                                           std::size_t max_threads) {
  const std::uint64_t file_bytes = file.bytes;
  if (file_bytes < format::kTfq6HeaderBytes || (file_bytes % format::kTfq6Align16k) != 0U) {
    return Fail(Rule::kContainer, "TFP6 file smaller than header or not 16 KiB aligned");
  }
  std::array<std::byte, format::kTfq6HeaderBytes> hdr_buf{};
  if (auto ok = ReadExactAt(file, 0ULL, hdr_buf, kNoItem); !ok) {
    return std::unexpected(ok.error());
  }
  auto hdr = ParseHeader(hdr_buf, file_bytes);
  if (!hdr) return std::unexpected(hdr.error());
  const Tfp6HeaderView h = *hdr;
  const std::uint64_t susv_cap_halfs = (h.off_weights - h.off_su_sv) / 2ULL;

  // Read metadata table (bounded by kMaxTfp6Tensors * 128 B = 8 MiB).
  const auto meta_bytes = static_cast<std::size_t>(h.num_tensors * format::kTfq6TensorMetaBytes);
  std::vector<std::byte> meta_buf(meta_bytes);
  if (meta_bytes > 0U) {
    if (auto ok = ReadExactAt(file, h.off_meta, meta_buf, kNoItem); !ok) {
      return std::unexpected(ok.error());
    }
  }

  Tfp6ParsedShard out;
  out.header = h;
  out.file_bytes = file_bytes;
  out.tensors.reserve(h.num_tensors);

  std::set<std::string> seen_names;
  std::uint64_t max_susv_end = h.off_su_sv;
  for (std::uint32_t i = 0; i < h.num_tensors; ++i) {
    const std::byte* mp = meta_buf.data() + (i * format::kTfq6TensorMetaBytes);
    auto ti = ParseOneMeta(mp, i, h, susv_cap_halfs, max_susv_end);
    if (!ti) return std::unexpected(ti.error());
    if (!seen_names.insert(ti->name).second) {
      return Fail(Rule::kContainer, "TFP6 duplicate tensor name", i, ItemKind::kTensor);
    }
    out.tensors.push_back(std::move(*ti));
  }

  // Hash the entire parsed prefix [0, h.off_weights) from the same open fd
  // so every SourceFile carries a valid SHA-256 receipt for publication.
  std::vector<std::byte> scratch(kStreamChunkBytes);
  {
    base::Sha256 prefix_hash;
    std::uint64_t done = 0;
    while (done < h.off_weights) {
      const auto chunk =
          static_cast<std::size_t>(std::min<std::uint64_t>(h.off_weights - done, scratch.size()));
      if (auto ok = ReadExactAt(file, done, std::span(scratch.data(), chunk), kNoItem); !ok) {
        return std::unexpected(ok.error());
      }
      prefix_hash.Update(std::span(scratch.data(), chunk));
      done += chunk;
    }
    out.parsed = ParsedPrefix{.bytes = h.off_weights, .sha256 = prefix_hash.Finish()};
  }

  // Validate finite scales/su/sv per tensor via bounded chunk reads.
  const auto check_file_f16 = [&](std::uint64_t off, std::uint64_t len, std::string_view what,
                                  std::uint64_t item) -> std::expected<void, Error> {
    std::uint64_t done = 0;
    while (done < len) {
      const auto chunk =
          static_cast<std::size_t>(std::min<std::uint64_t>(len - done, scratch.size()));
      if (auto ok = ReadExactAt(file, off + done, std::span(scratch.data(), chunk), item); !ok) {
        return std::unexpected(ok.error());
      }
      if (auto ok = CheckFiniteF16Span(std::span(scratch.data(), chunk), what, item); !ok) {
        return std::unexpected(ok.error());
      }
      done += chunk;
    }
    return {};
  };

  for (std::uint32_t i = 0; i < h.num_tensors; ++i) {
    const Tfp6TensorInfo& ti = out.tensors[i];
    if (auto ok = check_file_f16(ti.scales_file_offset, ti.scales_bytes,
                                 "TFP6 non-finite FP16 in block scales", i);
        !ok) {
      return std::unexpected(ok.error());
    }
    if ((ti.flags & format::kTfq6FlagHasSu) != 0U) {
      if (auto ok = check_file_f16(ti.su_file_offset, ti.su_bytes,
                                   "TFP6 non-finite FP16 in su vector", i);
          !ok) {
        return std::unexpected(ok.error());
      }
    }
    if ((ti.flags & format::kTfq6FlagHasSv) != 0U) {
      if (auto ok = check_file_f16(ti.sv_file_offset, ti.sv_bytes,
                                   "TFP6 non-finite FP16 in sv vector", i);
          !ok) {
        return std::unexpected(ok.error());
      }
    }
  }

  for (std::uint32_t i = 0; i < h.num_tensors; ++i) {
    Tfp6TensorInfo& ti = out.tensors[i];
    const bool is_mixed = (ti.flags & format::kTfq6FlagPerRowblkRate) != 0U;
    if (!is_mixed) {
      if (!format::Tfq6ValidRateX2(ti.rate_x2) || ti.block_meta_off != 0ULL) {
        return Fail(Rule::kQuantization,
                    "TFP6 invalid uniform tensor rate or unexpected block_meta_off", i,
                    ItemKind::kTensor);
      }
      const auto expect_words = format::Tfq6TensorU32Words(ti.r, ti.c, ti.rate_x2);
      if (!expect_words || ti.word_count != *expect_words) {
        return Fail(Rule::kContainer, "TFP6 uniform tensor word_count mismatch", i,
                    ItemKind::kTensor);
      }
    } else {
      const auto bm_len = format::Tfq6RowblkMetaBytes(ti.r / 128U);
      if (ti.rate_x2 != 0U || ti.block_meta_off == 0ULL || (ti.block_meta_off & 7ULL) != 0ULL ||
          ti.block_meta_off < max_susv_end || !bm_len ||
          !CheckRange(ti.block_meta_off, *bm_len, h.off_weights)) {
        return Fail(Rule::kBounds, "TFP6 invalid rowblk metadata range", i);
      }
      std::vector<std::byte> bm_buf(static_cast<std::size_t>(*bm_len));
      if (auto ok = ReadExactAt(file, ti.block_meta_off, bm_buf, i); !ok) {
        return std::unexpected(ok.error());
      }
      if (auto ok = ValidateRowblkMetaBytes(ti, bm_buf, i); !ok) {
        return std::unexpected(ok.error());
      }
    }
  }

  if (verify_checksums && !out.tensors.empty()) {
    const std::size_t workers =
        std::max<std::size_t>(1U, std::min(max_threads, out.tensors.size()));
    std::atomic<std::size_t> next_idx{0U};
    std::atomic<bool> failed{false};
    std::vector<std::optional<Error>> errors(workers);

    const auto worker = [&](std::size_t tid) {
      std::vector<std::byte> buf(kStreamChunkBytes);
      while (!failed.load(std::memory_order_relaxed)) {
        const std::size_t i = next_idx.fetch_add(1U, std::memory_order_relaxed);
        if (i >= out.tensors.size()) break;
        const Tfp6TensorInfo& ti = out.tensors[i];
        base::Xxh64 hasher(0ULL);
        std::uint64_t done = 0;
        while (done < ti.codes_bytes) {
          const auto chunk =
              static_cast<std::size_t>(std::min<std::uint64_t>(ti.codes_bytes - done, buf.size()));
          auto ok = ReadExactAt(file, ti.codes_file_offset + done, std::span(buf.data(), chunk), i);
          if (!ok) {
            errors[tid] = ok.error();
            failed.store(true, std::memory_order_relaxed);
            return;
          }
          hasher.Update(std::span(buf.data(), chunk));
          done += chunk;
        }
        if (hasher.Finish() != ti.weight_xxh64) {
          errors[tid] = Error{.rule = Rule::kContainer,
                              .reason = "TFP6 weight XXH64 checksum mismatch",
                              .kind = ItemKind::kTensor,
                              .item = i};
          failed.store(true, std::memory_order_relaxed);
          return;
        }
      }
    };

    if (workers == 1U) {
      worker(0U);
    } else {
      std::vector<std::thread> threads;
      threads.reserve(workers);
      for (std::size_t t = 0; t < workers; ++t) threads.emplace_back(worker, t);
      for (auto& th : threads) th.join();
    }
    for (const auto& e : errors) {
      if (e) return std::unexpected(*e);
    }
  }
  return out;
}

}  // namespace

std::expected<Checkpoint, Error> ParseTfq6Shard(std::span<const std::byte> bytes,
                                                std::string_view file_name, bool verify_checksums) {
  auto parsed = ValidateTfp6Shard(bytes, verify_checksums);
  if (!parsed) return std::unexpected(parsed.error());
  if (auto ok = CheckImportableShard(*parsed, 0U); !ok) {
    return std::unexpected(ok.error());
  }
  Checkpoint cp;
  cp.container = "tfq6";
  cp.files.push_back(SourceFile{
      .name = std::string(file_name),
      .bytes = bytes.size(),
      .parsed = parsed->parsed,
  });
  AppendShardTensors(*parsed, 0U, "", cp);
  return cp;
}

std::expected<Checkpoint, Error> ReadTfq6(const std::filesystem::path& path) {
  return ReadTfq6(path, ReadOptions{});
}

std::expected<Checkpoint, Error> ReadTfq6(const std::filesystem::path& path,
                                          const ReadOptions& options) {
  std::error_code ec;
  if (!std::filesystem::is_directory(path, ec)) {
    if (ec) return Fail(Rule::kIo, "failed to inspect TFQ6 path");
    auto opened = OpenCheckpointFile(path, 0U);
    if (!opened) return std::unexpected(opened.error());
    auto parsed = ValidateTfp6OpenFile(*opened, options.verify_tfq6_checksums, 4U);
    if (!parsed) return std::unexpected(parsed.error());
    if (auto ok = CheckImportableShard(*parsed, 0U); !ok) {
      return std::unexpected(ok.error());
    }
    std::filesystem::path abs_path = std::filesystem::absolute(path, ec);
    if (ec) return Fail(Rule::kIo, "failed to resolve absolute path for TFQ6 shard");
    Checkpoint cp;
    cp.container = "tfq6";
    cp.files.push_back(SourceFile{
        .name = path.filename().string(),
        .path = std::move(abs_path),
        .bytes = opened->bytes,
        .device = opened->device,
        .inode = opened->inode,
        .parsed = parsed->parsed,
    });
    AppendShardTensors(*parsed, 0U, "", cp);
    return cp;
  }

  std::vector<std::filesystem::path> tffp6_files;
  for (std::filesystem::directory_iterator it(path, ec), end; !ec && it != end; it.increment(ec)) {
    if (it->path().extension() == ".tffp6") {
      tffp6_files.push_back(it->path());
    }
  }
  if (ec) return Fail(Rule::kIo, "failed to list TFQ6 checkpoint directory");
  if (tffp6_files.empty()) {
    return Fail(Rule::kContainer, "TFQ6 directory contains no .tffp6 files");
  }
  if (tffp6_files.size() > kMaxSourceFiles) {
    return Fail(Rule::kBounds, "TFQ6 directory exceeds maximum source file count");
  }
  std::ranges::sort(tffp6_files);

  Checkpoint cp;
  cp.container = "tfq6";
  if (std::filesystem::exists(path / "config.json", ec)) {
    auto base = ReadSafetensors(path, options);
    if (!base) return std::unexpected(base.error());
    cp = std::move(*base);
    cp.container = "tfq6";
  }

  for (const auto& shard_path : tffp6_files) {
    if (cp.files.size() >= kMaxSourceFiles) {
      return Fail(Rule::kBounds, "checkpoint exceeds maximum source file count");
    }
    const auto file_index = static_cast<std::uint32_t>(cp.files.size());
    auto opened = OpenCheckpointFile(shard_path, file_index);
    if (!opened) return std::unexpected(opened.error());
    auto parsed = ValidateTfp6OpenFile(*opened, options.verify_tfq6_checksums, 4U);
    if (!parsed) return std::unexpected(parsed.error());
    if (auto ok = CheckImportableShard(*parsed, cp.tensors.size()); !ok) {
      return std::unexpected(ok.error());
    }
    std::filesystem::path abs_path = std::filesystem::absolute(shard_path, ec);
    if (ec) return Fail(Rule::kIo, "failed to resolve absolute path for TFQ6 shard");
    cp.files.push_back(SourceFile{
        .name = shard_path.filename().string(),
        .path = std::move(abs_path),
        .bytes = opened->bytes,
        .device = opened->device,
        .inode = opened->inode,
        .parsed = parsed->parsed,
    });
    AppendShardTensors(*parsed, file_index, FileStem(shard_path), cp);
  }
  return cp;
}

}  // namespace llmp::import
