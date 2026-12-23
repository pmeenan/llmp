// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "kernels/exl3/packed_tuning.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <vector>

#include "execution/registry.h"
#include "kernels/exl3/upstream_gemv.h"
namespace llmp::kernels::exl3 {
namespace {
struct Record {
  std::uint64_t key;
  int shape, threads, blocks, concurrency;
};
// Exact authenticated records from backend-proof-p0/results.json and
// backend-proof-p3/results.json (frozen linear sweep). Key
// arithmetic is the locked coop_autotune v4 contract, reproduced by that
// experiment's decode_tuning.py; unknown keys are refused, never tuned.
// tune-40-gemvoff: SHA-256 c6c01843042cde6ee97624ca83d32e694be2b3839fda8eb53b7d686c98d5fdd0
// P3 frozen linear sweep adds 6 records; every P0 record remains unchanged.
// P3 cache SHA-256 41bcd3b1937442965105ff6abb99184725468a3f85f7a8e354579dbe05af05d6
constexpr std::array<Record, 19> k40G{{
    {0xd0fc81a31552c98dULL, 2, 512, 14, 1}, {0xd63578982608a88dULL, 2, 512, 4, 1},
    {0x3454a980d3c6b624ULL, 2, 512, 14, 1}, {0x57386e01d1a9a7bdULL, 3, 512, 24, 2},
    {0x53d463e0a4022ca4ULL, 2, 512, 40, 1}, {0x4acbb86e36d304a9ULL, 2, 512, 48, 1},
    {0x4d0ebe1d454f4b20ULL, 3, 512, 24, 2}, {0x7b5285ddeeeb43bbULL, 1, 256, 48, 1},
    {0x0a80944c677f95a4ULL, 2, 512, 48, 1}, {0x0adb88759eae926fULL, 2, 512, 20, 1},
    {0xfb30a3966c8cf56fULL, 2, 512, 4, 1},  {0x6e33a8535d22716eULL, 2, 512, 22, 1},
    {0x04083b602e249aeeULL, 2, 512, 48, 1}, {0x86bd27f7a9a72c95ULL, 2, 512, 22, 1},
    {0x8bf61eecba5d0b95ULL, 2, 512, 4, 1},  {0xff44afd6051aee8cULL, 2, 512, 28, 1},
    {0x96c3d290271d3165ULL, 3, 512, 24, 2}, {0xdfc4f57634df780cULL, 2, 512, 34, 1},
    {0x64e1ba5f4b668f41ULL, 2, 512, 48, 1},
}};
// tune-45-gemvoff: SHA-256 e5de5226aa03bf1238b4fbe589c2b76e230c13a5fc77c0d888df535eb13748db
// P3 frozen linear sweep adds 11 records; every P0 record remains unchanged.
// P3 cache SHA-256 5c2d5f6238b417993ffe04b879a8780f4835c6914a25e32df05732cce627fc62
constexpr std::array<Record, 35> k45G{{
    {0x70b64a8fabaace97ULL, 2, 512, 14, 1}, {0x75ef4184bc60ad97ULL, 2, 512, 4, 1},
    {0xd40e6a6d6a1ead96ULL, 2, 512, 14, 1}, {0xf1d65f48332c4012ULL, 3, 512, 24, 2},
    {0x1cc4dceed059dfbbULL, 2, 512, 48, 1}, {0x609d526cbe92636aULL, 2, 512, 28, 1},
    {0x65d64961cf48426aULL, 2, 512, 4, 1},  {0xfd45228f001e693bULL, 2, 512, 14, 1},
    {0x57386e01d1a9a7bdULL, 3, 512, 24, 2}, {0x53d463e0a4022ca4ULL, 2, 512, 48, 1},
    {0x4acbb86e36d304a9ULL, 2, 512, 48, 1}, {0xaaafdf8adf560d85ULL, 2, 512, 28, 1},
    {0x9b04faabad347085ULL, 2, 512, 4, 1},  {0xce79e766c6ca79fcULL, 2, 512, 28, 1},
    {0x58d44e5d5139e2fbULL, 3, 512, 24, 2}, {0x8d954429d1cf048dULL, 2, 512, 40, 1},
    {0x5b18d8fabf40c7a4ULL, 2, 512, 20, 1}, {0x4b6df41b8d1f2aa4ULL, 2, 512, 4, 1},
    {0xf7c0b11d00ccdb0dULL, 2, 512, 28, 1}, {0x4d0ebe1d454f4b20ULL, 3, 512, 22, 2},
    {0x7b5285ddeeeb43bbULL, 2, 512, 48, 1}, {0xd3710d5a93d748bbULL, 2, 512, 48, 1},
    {0x0a80944c677f95a4ULL, 2, 512, 48, 1}, {0x04083b602e249aeeULL, 2, 512, 48, 1},
    {0xe6e8d0e268ffb17fULL, 2, 512, 28, 1}, {0xec21c7d779b5907fULL, 2, 512, 4, 1},
    {0x4a40f0c02773907eULL, 2, 512, 28, 1}, {0x9b855e86deb27d5aULL, 3, 512, 24, 2},
    {0x93860e83c43755c3ULL, 2, 512, 40, 1}, {0xd6cfd8bf7be74652ULL, 2, 512, 20, 1},
    {0xdc08cfb48c9d2552ULL, 2, 512, 4, 1},  {0xb305c8e39472cc43ULL, 2, 512, 28, 1},
    {0x96c3d290271d3165ULL, 3, 512, 24, 2}, {0xdfc4f57634df780cULL, 2, 512, 38, 1},
    {0x64e1ba5f4b668f41ULL, 2, 512, 48, 1},
}};
// tune-40: SHA-256 4760513062b614b29d254a8917d7fb0e7aa539e7b86223cee231cd8b351ff565
// P3 frozen linear sweep adds 2 records; every P0 record remains unchanged.
// P3 cache SHA-256 6977506009d453fd715bc2080dcd54278bc79d49f913ab6c3ba39333a295cd61
constexpr std::array<Record, 11> k40O{{
    {0xd0fc81a31552c98dULL, 2, 512, 14, 1},
    {0xd63578982608a88dULL, 2, 512, 4, 1},
    {0x3454a980d3c6b624ULL, 2, 512, 14, 1},
    {0x57386e01d1a9a7bdULL, 3, 512, 24, 2},
    {0x53d463e0a4022ca4ULL, 2, 512, 40, 1},
    {0x4acbb86e36d304a9ULL, 2, 512, 48, 1},
    {0x4d0ebe1d454f4b20ULL, 3, 512, 24, 2},
    {0x7b5285ddeeeb43bbULL, 1, 256, 48, 1},
    {0x0a80944c677f95a4ULL, 2, 512, 48, 1},
    {0x96c3d290271d3165ULL, 2, 512, 24, 2},
    {0x64e1ba5f4b668f41ULL, 1, 256, 48, 1},
}};
// tune-45: SHA-256 d85a85ae1029cf1d6e4b87a444aa505ca4c2cee39f3a0aa551f7823fa4ce6ae1
// P3 frozen linear sweep adds 10 records; every P0 record remains unchanged.
// P3 cache SHA-256 64cf8ecd8da2fde214d64d0163da9ca75dac004fe10ffd80a98705cac0d7ccb5
constexpr std::array<Record, 33> k45O{{
    {0x70b64a8fabaace97ULL, 2, 512, 14, 1}, {0x75ef4184bc60ad97ULL, 2, 512, 4, 1},
    {0xd40e6a6d6a1ead96ULL, 2, 512, 14, 1}, {0xf1d65f48332c4012ULL, 3, 512, 24, 2},
    {0x1cc4dceed059dfbbULL, 2, 512, 48, 1}, {0x609d526cbe92636aULL, 2, 512, 28, 1},
    {0x65d64961cf48426aULL, 2, 512, 4, 1},  {0xfd45228f001e693bULL, 2, 512, 14, 1},
    {0x57386e01d1a9a7bdULL, 3, 512, 24, 2}, {0x53d463e0a4022ca4ULL, 2, 512, 48, 1},
    {0x4acbb86e36d304a9ULL, 2, 512, 48, 1}, {0xaaafdf8adf560d85ULL, 2, 512, 28, 1},
    {0x9b04faabad347085ULL, 2, 512, 4, 1},  {0xce79e766c6ca79fcULL, 2, 512, 28, 1},
    {0x58d44e5d5139e2fbULL, 3, 512, 24, 2}, {0x8d954429d1cf048dULL, 2, 512, 40, 1},
    {0x5b18d8fabf40c7a4ULL, 2, 512, 20, 1}, {0x4b6df41b8d1f2aa4ULL, 2, 512, 4, 1},
    {0xf7c0b11d00ccdb0dULL, 2, 512, 28, 1}, {0x4d0ebe1d454f4b20ULL, 3, 512, 22, 2},
    {0x7b5285ddeeeb43bbULL, 2, 512, 48, 1}, {0xd3710d5a93d748bbULL, 2, 512, 48, 1},
    {0x0a80944c677f95a4ULL, 2, 512, 48, 1}, {0xe6e8d0e268ffb17fULL, 2, 512, 28, 1},
    {0xec21c7d779b5907fULL, 2, 512, 4, 1},  {0x4a40f0c02773907eULL, 2, 512, 28, 1},
    {0x9b855e86deb27d5aULL, 3, 512, 24, 2}, {0x93860e83c43755c3ULL, 2, 512, 48, 1},
    {0xd6cfd8bf7be74652ULL, 2, 512, 20, 1}, {0xdc08cfb48c9d2552ULL, 2, 512, 4, 1},
    {0xb305c8e39472cc43ULL, 2, 512, 28, 1}, {0x96c3d290271d3165ULL, 3, 512, 24, 2},
    {0x64e1ba5f4b668f41ULL, 2, 512, 48, 1},
}};
std::span<const Record> Records(FrozenCache cache) {
  switch (cache) {
    case FrozenCache::k40G:
      return k40G;
    case FrozenCache::k45G:
      return k45G;
    case FrozenCache::k40O:
      return k40O;
    case FrozenCache::k45O:
      return k45O;
  }
  return {};
}
std::uint64_t Mix(std::uint64_t h, std::uint64_t v) { return (h ^ v) * 1099511628211ULL; }
constexpr auto kTunedClass = CcClass::kBlackwell;
std::expected<Record, std::string> Lookup(format::Codebook codebook, FrozenCache cache,
                                          std::uint32_t arch, int sms, int rows, int k, int n,
                                          int bits, Output output, bool multi, bool half_bit) {
  if (half_bit || codebook != format::Codebook::kMcg || !MeasuredTuningDevice(arch, sms) ||
      rows < 1 || rows > 144 || k < 128 || n < 128 || k > kMaxDimension || n > kMaxDimension ||
      k % 128 || n % 128 || !RateCompiled(codebook, bits, half_bit))
    return std::unexpected("packed tuning does not cover this device or shape");
  const auto bucket =
      std::min(std::bit_ceil(static_cast<unsigned>(std::max(rows, multi ? 1 : 2))), 16U);
  std::uint64_t key = 1469598103934665603ULL;
  const std::array<std::uint64_t, 10> values{0,
                                             bucket,
                                             static_cast<unsigned>(k),
                                             static_cast<unsigned>(n),
                                             static_cast<unsigned>(bits),
                                             output == Output::kF32 ? 1U : 0U,
                                             0,
                                             static_cast<unsigned>(kTunedClass),
                                             static_cast<unsigned>(kTunedSms),
                                             1};
  for (const auto value : values) key = Mix(key, value);
  if (multi) key = Mix(Mix(key, 1), 2);
  key = Mix(key, 4);  // tuner version
  const auto records = Records(cache);
  const auto found = std::ranges::find(records, key, &Record::key);
  if (found == records.end()) return std::unexpected("no authenticated packed tuning record");
  if (found->shape < 1 || found->shape > kShapes ||
      found->threads != kBlockDim[static_cast<std::size_t>(found->shape)] || found->blocks < 1 ||
      found->concurrency != (multi ? 2 : 1))
    return std::unexpected("authenticated packed tuning record violates the kernel contract");
  return *found;
}
}  // namespace
bool MeasuredTuningDevice(std::uint32_t arch, int sms) {
  return UpstreamCcClass(execution::FeaturesForArch(arch)) == kTunedClass && sms == kTunedSms;
}
std::expected<GemmPlan, std::string> DefaultGemmPlan(format::Codebook codebook,
                                                     const PackedCapacity& capacity, int rows,
                                                     int k, int n, int bits, Output output,
                                                     bool multi, bool half_bit, bool row_tiles) {
  constexpr auto rates = kCompiledVariants;
  const auto* const rate = std::ranges::find(rates, Variant{bits, codebook, half_bit});
  const auto features = execution::FeaturesForArch(capacity.arch);
  if ((features & execution::kF16Mma) == 0U || capacity.sms < 1 ||
      (output != Output::kF16 && output != Output::kF32) || rate == rates.end() || rows < 1 ||
      rows > kMaxRows || k < 128 || n < 128 || k > kMaxDimension || n > kMaxDimension || k % 128 ||
      n % 128 ||
      static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(std::max(k, n)) *
              (multi ? 2U : 1U) >
          INT32_MAX ||
      static_cast<std::uint64_t>(k / 16) * static_cast<std::uint64_t>(n / 16) *
              ((16U * static_cast<unsigned>(bits)) + (half_bit ? 8U : 0U)) >
          INT32_MAX)
    return std::unexpected("no default packed EXL3 plan within kernel indexing bounds");
  const auto& counts =
      (multi ? capacity.multi : capacity.gemm)[output == Output::kF32 ? 1 : 0]
                                              [static_cast<std::size_t>(rate - rates.begin())];
  // The 16-row tile (D2f-1c, docs/experiments/m35-d2f1c/):
  // every 16-row shape reads the same weights, but a larger tile pays its
  // per-slice pipeline and split-K reduction over more of them. On the GB10
  // the 16x16x128 tile ran 1.05-1.50x slower than the best plan at 1-4 rows
  // on every measured product of at least 16 column tiles, the largest tile
  // with at least 16 column tiles (kMinColumnTiles) at the full grid was
  // within 11% of the best (most within 5%; d2f1c-screen2/3), and fewer column tiles lost to the
  // split-K reduction (2,816 x 2,048: 16x16x512 1.26x, 16x32x256 1.08x of 16x32x128). So: the
  // largest tile with at least 16 column tiles; on a tie (16x16x512 against 16x32x256, equal
  // area) the wider one at 2-3 bpw where it keeps 24 column tiles (n >= 12,288), else the one with
  // more columns; else the most column tiles, the larger tile on a tie. There the wider tile,
  // ExLlamaV3's autotuned pick, ran 1.015-1.065x faster at every screened row count (1-128;
  // mcg and mul1, 12,288-21,504 outputs); at 8,192 and 10,240 outputs it won at 1-8 rows but lost
  // up to 0.973x at 12-64, and at 4-6 bpw it ranged 0.984-1.053x at 1-8 rows, so those keep
  // D2f-1c's choice (X3K2, docs/experiments/m35-x3k2/). It does not depend on the rows (the
  // output and multi enter only through which kernels have a co-resident count), so a
  // row-invariant plan stays one, and the multi-GEMM takes the same tile as the single product, so
  // the two stay bit-identical per matrix (component_runner_qwen2_exl3_gpu_test). Unlocked for
  // Ampere+ (sm_80+) after RTX 3080 Ti (sm_86) decode screening confirmed shape 2 wins 1.24x.
  int tile16 = 0;
  if ((features & execution::kF16Mma) != 0U) {
    constexpr int kMinColumnTiles = 16;
    constexpr int kWideTieColumnTiles = 24;
    // Wider tile (shape 4 = 16x16x512) on area tie with shape 3 (16x32x256):
    // 2-4 bpw (including 2.5/3.5 half-bit) at >= 24 column tiles (n >= 12,288),
    // 3 bpw mul1 large decode matrices (max(k, n) >= 10,240, n >= 5,120; e.g.
    // 17408x5120 and 5120x10240 where shape 4 beats shape 3 across rows 1..4 on
    // GB10), and 5-8 bpw wide vocabulary heads (n >= 65,536, measured
    // 1.017-1.035x faster non-overlapping on GB10).
    const bool mul1_b3_wide = codebook == format::Codebook::kMul1 && !half_bit && bits == 3 &&
                              std::max(k, n) >= 10240 && n >= 5120;
    // Measured GB10 operator screen (e6b-mul1-rate-screen & e6b-mul1-guard-screen,
    // cold 256 MiB weight span): for mul1 1..3 bpw (including 1.5/2.5 half-bit)
    // with k >= 4096, shape 3 (16x32x256) beats shape 2 (16x32x128) at >= 9
    // column tiles (n >= 2304, e.g. DeepSeek-V4.1 5120x2304 gate/up) by
    // +7.1% to +34.3% across M=1..8. Shorter K (2816x2048) keeps 16 column tiles.
    const bool mul1_deep_k = (features & execution::kHwFp4) != 0U &&
                             codebook == format::Codebook::kMul1 &&
                             ((bits == 1 || bits == 2) || (bits == 3 && !half_bit)) && k >= 4096;
    const int min_column_tiles = mul1_b3_wide ? 10 : (mul1_deep_k ? 9 : kMinColumnTiles);
    const int wide_tie_column_tiles = mul1_b3_wide ? 10 : kWideTieColumnTiles;
    const bool wider_on_tie =
        (bits >= 2 && bits <= 4) || (!half_bit && bits >= 5 && bits <= 8 && n >= 65536);
    const auto better = [&](int a, int b) {  // is shape a preferred to shape b
      if (b == 0) return true;
      const auto ia = static_cast<std::size_t>(a);
      const auto ib = static_cast<std::size_t>(b);
      const int ca = n / kTileN[ia];
      const int cb = n / kTileN[ib];
      const bool wa = ca >= min_column_tiles;
      const bool wb = cb >= min_column_tiles;
      const int area_a = kTileK[ia] * kTileN[ia];
      const int area_b = kTileK[ib] * kTileN[ib];
      if (wa != wb) return wa;
      if (wa) {
        if (area_a != area_b) return area_a > area_b;
        return (wider_on_tie && std::min(ca, cb) >= wide_tie_column_tiles) ? ca < cb : ca > cb;
      }
      return ca != cb ? ca > cb : area_a > area_b;
    };
    for (int shape = 1; shape <= kShapes; ++shape) {
      const auto at = static_cast<std::size_t>(shape);
      if (kTileM[at] != 16 || k % kTileK[at] || n % kTileN[at] || counts[at - 1] <= 0) continue;
      if (better(shape, tile16)) tile16 = shape;
    }
  }
  GemmPlan best{};
  std::uint64_t work = std::numeric_limits<std::uint64_t>::max();
  for (int shape = 1; shape <= kShapes; ++shape) {
    const auto at = static_cast<std::size_t>(shape);
    if (k % kTileK[at] || n % kTileN[at] || counts[at - 1] <= 0) continue;
    if (tile16 != 0 && kTileM[at] == 16 && shape != tile16) continue;
    // The 32/48/64-row tiles only where the caller accepts a row-dependent
    // plan (row_tiles), and only once a tile replaces at least two 16-row
    // passes (upstream's exl3_gemm_shape_compat). Shapes 8 and 9 (K=16,
    // 2 CTAs/SM, 1-bar mainloop) are enabled on kHwFp4 devices; on
    // pre-Blackwell kF16Mma devices, Shape 9 (64x16x128) is unlocked only on wide
    // matrices (k >= 4096, n >= 4096) where 64-row tiles need fewer passes
    // than 48-row Shape 6 (measured +13-16% over Shape 7 on RTX 3080 Ti,
    // 32/32 variants, avoiding split-K lock contention on narrow widths).
    if (kTileM[at] > 16 && (!row_tiles || rows <= kTileM[at] / 2)) continue;
    if (shape >= 8) {
      if (counts[at - 1] < 2 * capacity.sms) continue;
      if ((features & execution::kHwFp4) == 0U) {
        if ((features & execution::kF16Mma) == 0U || shape != 9 || k < 4096 || n < 4096 ||
            ((rows + 63) / 64) >= ((rows + 47) / 48)) {
          continue;
        }
      }
    }
    const int slices = (k / kTileK[at]) * (n / kTileN[at]);
    // Cap 16-row decode tiles at 1 CTA/SM so exact SMEM does not double split-K
    // lock/partial-reduction traffic on bandwidth-bound decode; multi-row prefill
    // tiles (Shapes 8/9) use full 2-CTA/SM occupancy with parallel M-slabs.
    const int max_resident =
        kTileM[at] == 16 ? std::min(counts[at - 1], capacity.sms) : counts[at - 1];
    const int concurrency = (multi && max_resident >= 2 && slices >= max_resident / 2) ? 2 : 1;
    int blocks = std::min({max_resident / concurrency, slices, INT32_MAX / slices});
    // On high-bit (5-8 bpw) 16-row decode GEMMs with very few column tiles
    // (col_tiles < 16, e.g. n=512..1024), capping split-K to 4 blocks per
    // column tile avoids heavy lock contention (e.g. 12 blocks/col on n=512).
    if (kTileM[at] == 16 && !multi && !half_bit && bits >= 5 &&
        (features & execution::kHwFp4) != 0U) {
      const int col_tiles = n / kTileN[at];
      if (col_tiles > 0 && col_tiles < 16) {
        blocks = std::min(blocks, col_tiles * 4);
      }
    }
    if (blocks <= 0) continue;
    // Every pass over the rows reads and decodes the whole weight matrix
    // again. A pass of a 32/48/64-row tile measured no slower than a 16-row
    // tile's at the same split-K work on the GB10 (D2's tile screen,
    // docs/experiments/m35-d2-exllamav3/), so passes count alike. Without
    // row_tiles every shape takes the same passes and the choice is the
    // row-independent four-shape one.
    const auto passes =
        row_tiles ? static_cast<std::uint64_t>((rows + kTileM[at] - 1) / kTileM[at]) : 1U;
    const auto serial = passes * static_cast<std::uint64_t>((slices + blocks - 1) / blocks) *
                        static_cast<unsigned>(kTileK[at]) * static_cast<unsigned>(kTileN[at]);
    if (serial < work) {
      work = serial;
      best = {shape, blocks};
    }
  }
  if (best.shape == 0) return std::unexpected("no resident packed EXL3 kernel divides this shape");
  return best;
}

std::expected<MultiGemmPlan, std::string> DefaultMultiGemmPlan(format::Codebook codebook,
                                                               const PackedCapacity& capacity,
                                                               int rows, int k, int n, int bits,
                                                               Output output, bool half_bit,
                                                               bool row_tiles) {
  const auto r =
      DefaultGemmPlan(codebook, capacity, rows, k, n, bits, output, true, half_bit, row_tiles);
  if (!r) return std::unexpected(r.error());
  const auto at = static_cast<std::size_t>(r->shape);
  const int slices = (k / kTileK[at]) * (n / kTileN[at]);
  constexpr auto rates = kCompiledVariants;
  const auto* const rate = std::ranges::find(rates, Variant{bits, codebook, half_bit});
  if (rate == rates.end()) return std::unexpected("unsupported rate");
  const auto& counts =
      capacity
          .multi[output == Output::kF32 ? 1 : 0][static_cast<std::size_t>(rate - rates.begin())];
  const int max_resident =
      kTileM[at] == 16 ? std::min(counts[at - 1], capacity.sms) : counts[at - 1];
  const int concurrency = (max_resident >= 2 && slices >= max_resident / 2) ? 2 : 1;
  return MultiGemmPlan{r->shape, r->blocks, concurrency};
}

std::expected<SiblingPlan, std::string> DefaultSiblingPlan(format::Codebook codebook,
                                                           const PackedCapacity& capacity, int rows,
                                                           int k, std::span<const int> ns, int bits,
                                                           Output output, bool half_bit) {
  constexpr auto rates = kCompiledVariants;
  const auto* const rate = std::ranges::find(rates, Variant{bits, codebook, half_bit});
  if ((execution::FeaturesForArch(capacity.arch) & execution::kF16Mma) == 0U || capacity.sms < 1 ||
      (output != Output::kF16 && output != Output::kF32) || rate == rates.end() || rows < 1 ||
      rows > 32 || k < kHadamardBlock || k > kMaxDimension || (k % kHadamardBlock) != 0 ||
      (ns.size() != 2 && ns.size() != 3)) {
    return std::unexpected("sibling EXL3 plan arguments out of bounds");
  }
  const int count = static_cast<int>(ns.size());
  constexpr auto kIntMax = static_cast<std::uint64_t>(INT32_MAX);
  if (static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(k) *
          static_cast<std::uint64_t>(count) >
      kIntMax) {
    return std::unexpected("sibling EXL3 input extent exceeds int32 index bounds");
  }
  const std::uint64_t trellis_stride =
      (16ULL * static_cast<std::uint64_t>(bits)) + (half_bit ? 8ULL : 0ULL);
  for (const int n : ns) {
    if (n < kHadamardBlock || n > kMaxDimension || (n % kHadamardBlock) != 0) {
      return std::unexpected("sibling EXL3 output width out of bounds");
    }
    if (static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(n) > kIntMax ||
        static_cast<std::uint64_t>(k / 16) * static_cast<std::uint64_t>(n / 16) * trellis_stride >
            kIntMax) {
      return std::unexpected("sibling EXL3 weight or output extent exceeds int32 index bounds");
    }
  }
  const auto& counts =
      capacity
          .multi[output == Output::kF32 ? 1 : 0][static_cast<std::size_t>(rate - rates.begin())];

  // Collect sorted unique widths as candidate column-slice targets.
  std::vector<int> candidates(ns.begin(), ns.end());
  std::ranges::sort(candidates);
  candidates.erase(std::ranges::unique(candidates).begin(), candidates.end());

  SiblingPlan best{};
  std::int64_t best_max_n = 0;
  std::int64_t best_blocks = 0;
  int best_area = 0;
  int best_tile_n = 0;
  int best_col_tiles = 0;
  bool best_enough_cols = false;
  const bool prefer_wider_on_tie = bits <= 4;

  // Evaluate all 16-row tile shapes (shapes 1..4).
  for (int shape = 1; shape <= kShapes; ++shape) {
    const auto at = static_cast<std::size_t>(shape);
    if (kTileM[at] != 16 || (k % kTileK[at]) != 0 || counts[at - 1] < 2) continue;
    bool all_div = true;
    for (const int n : ns) {
      if ((n % kTileN[at]) != 0) {
        all_div = false;
        break;
      }
    }
    if (!all_div) continue;
    const int resident = std::min(counts[at - 1], capacity.sms);
    const int area = kTileK[at] * kTileN[at];

    for (const int target_w : candidates) {
      if ((target_w % kTileN[at]) != 0 || (target_w % kHadamardBlock) != 0) continue;
      SiblingPlan cand{};
      cand.shape = shape;
      int total_slices = 0;
      int max_slice_n = 0;
      std::uint64_t min_kn_slices = kIntMax;
      std::uint64_t max_kn_slices = 0;
      bool ok = true;
      for (int i = 0; i < count; ++i) {
        const int n = ns[static_cast<std::size_t>(i)];
        int sn = n;
        int sc = 1;
        if (n > target_w) {
          if ((n % target_w) != 0) {
            ok = false;
            break;
          }
          sn = target_w;
          sc = n / target_w;
        }
        const std::uint64_t kn_slices = static_cast<std::uint64_t>(k / kTileK[at]) *
                                        static_cast<std::uint64_t>(sn / kTileN[at]);
        if (kn_slices == 0 || kn_slices > kIntMax) {
          ok = false;
          break;
        }
        cand.slice_n[static_cast<std::size_t>(i)] = sn;
        cand.slice_count[static_cast<std::size_t>(i)] = sc;
        total_slices += sc;
        max_slice_n = std::max(max_slice_n, sn);
        min_kn_slices = std::min(min_kn_slices, kn_slices);
        max_kn_slices = std::max(max_kn_slices, kn_slices);
      }
      if (!ok || total_slices < 2 || total_slices > kMaxSiblingSlices || total_slices > resident) {
        continue;
      }
      if (static_cast<std::uint64_t>(total_slices) *
              static_cast<std::uint64_t>(max_slice_n / kHadamardBlock) >
          1024ULL * 1024ULL) {
        continue;
      }
      const int max_blocks_by_slice = static_cast<int>(kIntMax / max_kn_slices);
      const int blocks =
          std::min({resident / total_slices, static_cast<int>(min_kn_slices), max_blocks_by_slice});
      if (blocks < 1) continue;
      // Minimize critical-path columns per block (max_slice_n / blocks), so
      // unequal-width siblings balance across SMs instead of leaving small
      // slices idle. On a tie, avoid severe split-K lock serialization by
      // requiring at least min(blocks, 4) column tiles per slice before
      // preferring larger tile area; on an area tie (Shape 3 vs Shape 4),
      // prefer wider tile_n at <= 4 bpw and more column tiles (Shape 3) at
      // >= 5 bpw, then fewer slices.
      const int col_tiles = max_slice_n / kTileN[at];
      const bool enough_cols = col_tiles >= std::min(blocks, 4);
      const std::int64_t lhs = static_cast<std::int64_t>(max_slice_n) * best_blocks;
      const std::int64_t rhs = best_max_n * static_cast<std::int64_t>(blocks);
      const bool tile_n_better =
          prefer_wider_on_tie ? (kTileN[at] > best_tile_n) : (kTileN[at] < best_tile_n);
      bool better = best.shape == 0 || lhs < rhs;
      if (!better && lhs == rhs) {
        if (enough_cols != best_enough_cols) {
          better = enough_cols;
        } else if (!enough_cols) {
          better = col_tiles > best_col_tiles ||
                   (col_tiles == best_col_tiles && area > best_area) ||
                   (col_tiles == best_col_tiles && area == best_area && total_slices < best.slices);
        } else {
          better = area > best_area || (area == best_area && tile_n_better) ||
                   (area == best_area && kTileN[at] == best_tile_n && total_slices < best.slices);
        }
      }
      if (better) {
        cand.blocks = blocks;
        cand.slices = total_slices;
        cand.max_slice_n = max_slice_n;
        best = cand;
        best_max_n = max_slice_n;
        best_blocks = blocks;
        best_area = area;
        best_tile_n = kTileN[at];
        best_col_tiles = col_tiles;
        best_enough_cols = enough_cols;
      }
    }
  }
  if (best.shape == 0) {
    return std::unexpected("no resident column-sliced EXL3 multi-GEMM plan fits this shape");
  }
  return best;
}

bool DeviceDeclinesGemv(std::uint32_t arch, int bits, int rows, int k, int n,
                        const GemvPlan& plan) {
  (void)rows;
  if ((execution::FeaturesForArch(arch) & execution::kHwFp4) == 0U) return false;
  if (plan.config == 0) {
    // Decline narrow GEMV when it spills across multiple waves (blocks < n/32),
    // or on 4-bit mid-narrow outputs (512 <= n < 1024, e.g. 28 blocks on 48 SMs)
    // when k >= 4096 (e.g. 4864x896 across rows 1..4). Smaller k (e.g. 896x896
    // O-proj at C4) stays on GEMV to avoid split-K reduction overhead.
    return plan.blocks < n / GemvColumns(0) || (bits == 4 && n >= 512 && n < 1024 && k >= 4096);
  }
  return (bits == 2 && k >= 5120) || (bits == 4 && k >= 4096 && n >= 12288);
}

std::optional<GemvPlan> DeviceGemvPlan(std::uint32_t arch, format::Codebook codebook, int rows,
                                       int k, int n, int bits, int narrow_coresident,
                                       int wide_coresident, bool half_bit,
                                       std::optional<bool> tuned_prefer_gemv) {
  if (!GemvRateCompiled(codebook, bits, half_bit) || rows < 1 || rows > kGemvMaxRows ||
      k < kHadamardBlock || n < kHadamardBlock || (k % kHadamardBlock) != 0 ||
      (n % kHadamardBlock) != 0) {
    return std::nullopt;
  }
  if (tuned_prefer_gemv.has_value() && !*tuned_prefer_gemv) {
    return std::nullopt;
  }
  const auto cc = UpstreamCcClass(execution::FeaturesForArch(arch));
  const auto upstream = UpstreamGemvPlan(cc, rows, k, n, bits, UpstreamCodebook(codebook),
                                         narrow_coresident, wide_coresident, half_bit);
  if (tuned_prefer_gemv.has_value() && *tuned_prefer_gemv) {
    if (upstream) return upstream;
    if (wide_coresident > 0 && n >= GemvColumns(1)) {
      const int groups = n / GemvColumns(1);
      return GemvPlan{.config = 1, .blocks = std::min(groups, wide_coresident)};
    }
    if (narrow_coresident > 0 && n >= GemvColumns(0)) {
      const int groups = n / GemvColumns(0);
      return GemvPlan{.config = 0, .blocks = std::min(groups, narrow_coresident)};
    }
    return std::nullopt;
  }
  const auto features = execution::FeaturesForArch(arch);
  const bool has_hw_fp4 = (features & execution::kHwFp4) != 0U;
  // Measured GB10 operator screens (e6b-mul1-rate-screen, e6b-mul1-guard-screen,
  // cold 256 MiB weight span): for mul1 1..3 bpw (excluding 2.5 bpw half-bit)
  // on mid-sized matrices (k <= 5120, n <= 5120, max(k, n) >= 4096) with at
  // least one side < 5120 (2304x5120, 5120x2304, 4096x4096), 16-row packed GEMM
  // (gemm3, 48 CTAs) beats wide/narrow GEMV across M=1..8. Square 5120x5120 is
  // excluded so it keeps wide GEMV where GEMV beats dispatched gemm3 (e.g.
  // 1bpw: 35.26 vs 36.65 us; 1.5bpw: 39.54 vs 40.43 us in the matched screen).
  // Larger Gemma-4-31B projections (e.g. 21504x5376) also keep GEMV.
  if (has_hw_fp4 && codebook == format::Codebook::kMul1 &&
      ((bits == 1 || bits == 2) || (bits == 3 && !half_bit)) && k <= 5120 && n <= 5120 &&
      std::min(k, n) < 5120 && std::max(k, n) >= 4096) {
    return std::nullopt;
  }
  if (upstream && !DeviceDeclinesGemv(arch, bits, rows, k, n, *upstream)) {
    if (!has_hw_fp4 && upstream->config == 0 && n / GemvColumns(0) > narrow_coresident &&
        wide_coresident > 0 && n / GemvColumns(1) <= wide_coresident) {
      return GemvPlan{.config = 1, .blocks = n / GemvColumns(1)};
    }
    return upstream;
  }
  if (has_hw_fp4 && !half_bit && (bits == 2 || bits == 4) && k >= 8192 && (n % 512) != 0 &&
      wide_coresident > 0) {
    const int groups = n / GemvColumns(1);
    if (groups >= wide_coresident / 2 && groups <= wide_coresident) {
      return GemvPlan{.config = 1, .blocks = groups};
    }
  }
  // Measured GB10 operator A/B (e6-k1-gemv-ab, e6b-mul1-rate-screen, cold
  // 256 MiB weight span) for 1-bit mul1 (K2=2) wide GEMV (config 1, 64 cols/CTA):
  //   - 5120x2304 (6,940 Mia matrices): V1 b=36 32.75-32.81 us vs G3 20.52-22.54 us -> OFF.
  //   - 2304x5120 (2,488 Mia matrices): V1 b=80 20.67-20.77 us vs G3 20.51-20.57 us -> OFF.
  //   - 5120x5120: V1 b=80 35.26-35.36 us vs dispatched G3 36.65-36.90 us (G4 34.85-38.97 us)
  //     -> NOT excluded by the mid-sized rule above; stays on existing default fallback.
  // On Blackwell (sm_120+), half-integer mul1 rates (1.5/2.5/3.5 bpw) use the
  // 0-SMEM, 0-barrier wide GEMV path for large matrices (n >= 4096, e.g.
  // gemma-4-31b 5376/21504) when it fills at least half the device (single wave
  // for all decode rows, or multi-wave for M=1..2). Smaller attention widths
  // (n < 4096, e.g. gemma-4-26b Q/K/V) stay on fused SiblingGemm/GEMM because
  // 2.5 bpw narrow GEMV leaves 12/32 lanes idle per load (LSTRIDE=20) and
  // splits fused Q/K/V launches.
  if (has_hw_fp4 && half_bit && codebook == format::Codebook::kMul1 && bits >= 1 && bits <= 3 &&
      n >= 4096 && wide_coresident > 0) {
    const int groups = n / GemvColumns(1);
    if (groups >= wide_coresident / 2 && (groups <= wide_coresident || rows <= 2)) {
      return GemvPlan{.config = 1, .blocks = std::min(groups, wide_coresident)};
    }
  }
  // On Blackwell (sm_120+), 2-bit and 3-bit decode products with k <= 4096
  // (e.g. 4096x4096) that miss narrow GEMV (n/32 > narrow_coresident) or
  // upstream's Ada-only 3-bit rule otherwise fall back to 93 KiB SMEM
  // exl3_gemm_kernel with 30-43% barrier stalls (ncu GB10). Route them to wide
  // GEMV (64 cols/CTA, 0 SMEM, 0 mainloop barriers) whenever the wide grid fits
  // in one wave and fills at least half the device. For M=1..2 decode with
  // k in (4096, 16384] (e.g. mistral-small-4, gemma-4-31b, qwen3.8-27b), also
  // route to wide GEMV to avoid exl3_gemm_kernel's 1-CTA/SM barrier stalls.
  if (has_hw_fp4 && !half_bit && (bits == 2 || bits == 3) && wide_coresident > 0) {
    const int groups = n / GemvColumns(1);
    if (k <= 4096 && groups >= wide_coresident / 2 && groups <= wide_coresident) {
      return GemvPlan{.config = 1, .blocks = groups};
    }
    if (k > 4096 && k <= 16384 && rows <= 2 && groups >= wide_coresident / 2) {
      return GemvPlan{.config = 1, .blocks = std::min(groups, wide_coresident)};
    }
  }
  // On Blackwell (sm_120+), 4-bit mul1 large decode products with n in [5120, 10240] and
  // max(k, n) >= 10240 (e.g. 17408x5120, 5120x10240) run faster on wide GEMV
  // (80-96 co-resident blocks) than on 48-block shape-3 GEMM across rows 1..4.
  if (has_hw_fp4 && codebook == format::Codebook::kMul1 && !half_bit && bits == 4 &&
      std::max(k, n) >= 10240 && n >= 5120 && n <= 10240 && wide_coresident > 0) {
    const int groups = n / GemvColumns(1);
    const int blocks = std::min(groups, wide_coresident);
    if (blocks >= wide_coresident / 2) {
      return GemvPlan{.config = 1, .blocks = blocks};
    }
  }
  return std::nullopt;
}

std::expected<GemmPlan, std::string> FrozenGemmPlan(format::Codebook codebook, FrozenCache cache,
                                                    std::uint32_t arch, int sms, int rows, int k,
                                                    int n, int bits, Output output, bool half_bit) {
  const auto r = Lookup(codebook, cache, arch, sms, rows, k, n, bits, output, false, half_bit);
  if (!r) return std::unexpected(r.error());
  return GemmPlan{r->shape, r->blocks};
}
std::expected<MultiGemmPlan, std::string> FrozenMultiGemmPlan(format::Codebook codebook,
                                                              FrozenCache cache, std::uint32_t arch,
                                                              int sms, int rows, int k, int n,
                                                              int bits, Output output,
                                                              bool half_bit) {
  const auto r = Lookup(codebook, cache, arch, sms, rows, k, n, bits, output, true, half_bit);
  if (!r) return std::unexpected(r.error());
  return MultiGemmPlan{r->shape, r->blocks, r->concurrency};
}
}  // namespace llmp::kernels::exl3
