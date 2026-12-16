// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The base module: diagnostic reports and SHA-256.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/process_retention.h"
#include "base/report.h"
#include "base/sha256.h"
#include "base/sha256_internal.h"
#include "base/xxh3.h"

namespace {

using llmp::base::FormatBytes;

TEST(FormatBytes, BelowOneKibibyteIsBytes) {
  EXPECT_EQ(FormatBytes(0), "0 B");
  EXPECT_EQ(FormatBytes(1023), "1023 B");
}

TEST(FormatBytes, ExactUnitsAreWhole) {
  EXPECT_EQ(FormatBytes(1024), "1 KiB");
  EXPECT_EQ(FormatBytes(4096), "4 KiB");
  EXPECT_EQ(FormatBytes(std::uint64_t{2} << 20), "2 MiB");
  EXPECT_EQ(FormatBytes(std::uint64_t{3} << 40), "3 TiB");
  EXPECT_EQ(FormatBytes(std::uint64_t{1} << 63), "8 EiB");
}

TEST(FormatBytes, OthersHaveOneDecimal) {
  EXPECT_EQ(FormatBytes(1536), "1.5 KiB");
  EXPECT_EQ(FormatBytes(std::uint64_t{127598832} * 1024), "121.7 GiB");
  EXPECT_EQ(FormatBytes(std::numeric_limits<std::uint64_t>::max()), "16.0 EiB");
}

TEST(FormatBytes, RoundsUpToTheNextUnit) {
  EXPECT_EQ(FormatBytes((std::uint64_t{1} << 30) - 1), "1.0 GiB");
  EXPECT_EQ(FormatBytes((std::uint64_t{1} << 20) - 1), "1.0 MiB");
  EXPECT_EQ(FormatBytes((std::uint64_t{1023} << 20) + (std::uint64_t{900} << 10)), "1023.9 MiB");
}

TEST(Report, SectionsKeepTheirOrder) {
  llmp::base::Report report;
  report.AddSection("first").Add("a", "1");
  llmp::base::ReportSection& second = report.AddSection("second");
  second.Add("b", "2");
  second.Add("c", "3");
  ASSERT_EQ(report.sections.size(), 2U);
  EXPECT_EQ(report.sections[0].title, "first");
  ASSERT_EQ(report.sections[1].lines.size(), 2U);
  EXPECT_EQ(report.sections[1].lines[1].key, "c");
  EXPECT_EQ(report.sections[1].lines[1].value, "3");
}

TEST(Printable, EscapesWhatCouldForgeOrHideText) {
  using llmp::base::Printable;
  EXPECT_EQ(Printable("plain caf\xc3\xa9"), "plain caf\xc3\xa9");
  EXPECT_EQ(Printable("a\nb\tc\x7f"), "a\\x0ab\\x09c\\x7f");
  EXPECT_EQ(Printable("\xc2\x9b"
                      "31m"),
            "\\u009b31m");  // C1 CSI
  // NOLINTNEXTLINE(misc-misleading-bidirectional): the override is the input
  EXPECT_EQ(Printable("x\xe2\x80\xae"
                      "y"),
            "x\\u202ey");                                   // right-to-left override
  EXPECT_EQ(Printable("\xff\xc3"), "\\xff\\xc3");           // not UTF-8
  EXPECT_EQ(Printable("\xe0\x80\x80"), "\\xe0\\x80\\x80");  // overlong
}

TEST(Printable, EscapesSeparatorsAndTags) {
  using llmp::base::Printable;
  EXPECT_EQ(Printable("a\xe2\x80\xa8"
                      "b"),
            "a\\u2028b");                                // line separator
  EXPECT_EQ(Printable("\xf3\xa0\x80\x81"), "\\ue0001");  // a tag character
}

std::string Sha256Hex(std::string_view text) {
  return llmp::base::ToHex(llmp::base::Sha256().Update(text).Finish());
}

// FIPS 180-4's examples (NIST's SHA-256 example values).
// An owner kept for the process stays reachable and is counted; a null one
// is not kept.
TEST(ProcessRetention, KeepsEachOwnerAndIgnoresNull) {
  const auto before = llmp::base::ProcessRetained();
  static const int owner = 0;
  llmp::base::RetainForProcess(&owner);
  llmp::base::RetainForProcess(nullptr);
  EXPECT_EQ(llmp::base::ProcessRetained(), before + 1);
}

TEST(Sha256, MatchesTheStandardsExamples) {
  EXPECT_EQ(Sha256Hex(""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  EXPECT_EQ(Sha256Hex("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  EXPECT_EQ(Sha256Hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
  EXPECT_EQ(Sha256Hex(std::string(1000000, 'a')),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

// RFC 4231 test cases 1, 2 and 6 (a key longer than a block).
TEST(HmacSha256, MatchesRfc4231) {
  const auto hmac = [](std::span<const std::uint8_t> key, std::string_view message) {
    return llmp::base::ToHex(llmp::base::HmacSha256(key, std::as_bytes(std::span(message))));
  };
  const std::vector<std::uint8_t> key1(20, 0x0b);
  EXPECT_EQ(hmac(key1, "Hi There"),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7");
  const std::string_view jefe = "Jefe";
  const std::vector<std::uint8_t> key2(jefe.begin(), jefe.end());
  EXPECT_EQ(hmac(key2, "what do ya want for nothing?"),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843");
  const std::vector<std::uint8_t> key6(131, 0xaa);
  EXPECT_EQ(hmac(key6, "Test Using Larger Than Block-Size Key - Hash Key First"),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54");
}

// Lengths around the padding's boundaries, against Python's hashlib.
TEST(Sha256, PadsEveryLengthAroundABlock) {
  EXPECT_EQ(Sha256Hex(std::string(55, 'x')),
            "d5e285683cd4efc02d021a5c62014694958901005d6f71e89e0989fac77e4072");
  EXPECT_EQ(Sha256Hex(std::string(56, 'x')),
            "04c26261370ee7541549d16dee320c723e3fd14671e66a099afe0a377c16888e");
  EXPECT_EQ(Sha256Hex(std::string(63, 'x')),
            "75220b47218278e656f2013bb8f0c455a25eaf01e86c64924e9d48d89776d6f2");
  EXPECT_EQ(Sha256Hex(std::string(64, 'x')),
            "7ce100971f64e7001e8fe5a51973ecdfe1ced42befe7ee8d5fd6219506b5393c");
  EXPECT_EQ(Sha256Hex(std::string(65, 'x')),
            "9537c5fdf120482f7d58d25e9ed583f52c02b4e304ea814db1633ad565aed7e9");
  EXPECT_EQ(Sha256Hex(std::string(119, 'x')),
            "000b48d4edf0fa7bee3c6236ecd2785baa5db4eeb8bb54341b029e0d9fa5fb0c");
  EXPECT_EQ(Sha256Hex(std::string(120, 'x')),
            "13f05a0b594787f5ecd315edc96141bd3243203d1b7d4f0836f37308b276ba98");
}

// Any split of the input gives the digest of the whole.
TEST(Sha256, UpdatesInPiecesHashTheWhole) {
  std::vector<std::byte> bytes;
  for (int round = 0; round < 3; ++round) {
    for (int i = 0; i < 256; ++i) {
      bytes.push_back(static_cast<std::byte>(i));
    }
  }
  const std::string want = "f3a25aa93aa2fbba28d79260535bbd6a5eb0fc1c24a8b0f04e12b484c1dfe363";
  EXPECT_EQ(llmp::base::ToHex(llmp::base::Sha256().Update(bytes).Finish()), want);
  for (const std::size_t piece : {std::size_t{1}, std::size_t{7}, std::size_t{63}, std::size_t{64},
                                  std::size_t{65}, std::size_t{200}}) {
    llmp::base::Sha256 hash;
    for (std::size_t at = 0; at < bytes.size(); at += piece) {
      hash.Update(std::span(bytes).subspan(at, std::min(piece, bytes.size() - at)));
      // An empty update, whose span has no data pointer, changes nothing.
      hash.Update(std::span<const std::byte>());
    }
    EXPECT_EQ(llmp::base::ToHex(hash.Finish()), want) << piece;
  }
}

namespace sha = llmp::base::sha256_internal;

llmp::base::Sha256Digest ScalarDigest(std::span<const std::byte> message) {
  sha::State state = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  std::vector<std::uint8_t> padded;
  for (auto byte : message) padded.push_back(std::to_integer<std::uint8_t>(byte));
  padded.push_back(0x80);
  while (padded.size() % 64 != 56) padded.push_back(0);
  const auto bits = static_cast<std::uint64_t>(message.size()) * 8;
  for (unsigned i = 0; i < 8; ++i)
    padded.push_back(static_cast<std::uint8_t>(bits >> (56 - 8 * i)));
  sha::Scalar(state, padded.data(), padded.size() / 64);
  llmp::base::Sha256Digest digest{};
  for (std::size_t i = 0; i < state.size(); ++i)
    for (unsigned byte = 0; byte < 4; ++byte)
      digest[i * 4 + byte] = static_cast<std::uint8_t>(state[i] >> (24 - 8 * byte));
  return digest;
}

TEST(Sha256, CompressionDispatchPreservesStatesAcrossBlocksAndAlignments) {
  EXPECT_EQ(sha::Select(false), sha::Scalar);
  const auto hardware = sha::ArmCompressor();
  EXPECT_EQ(sha::Select(true), hardware ? hardware : sha::Scalar);
  for (const auto compressor : {sha::Select(false), sha::Select(true)}) {
    sha::State empty{1, 2, 3, 4, 5, 6, 7, 8};
    const auto before = empty;
    compressor(empty, nullptr, 0);
    EXPECT_EQ(empty, before);
    for (std::size_t offset = 0; offset < 32; ++offset) {
      for (std::size_t count : {1U, 2U, 3U, 16U, 31U}) {
        // The last block ends exactly at the allocation boundary.
        std::vector<std::uint8_t> input(offset + count * 64);
        for (std::size_t i = 0; i < input.size(); ++i)
          input[i] = static_cast<std::uint8_t>((i * 29 + offset * 17) % 256);
        sha::State expected{0, 0xffffffff, 0x87654321, 17, 0x80000000, 0x12345678, 91, 0xfedcba98};
        auto actual = expected;
        for (std::size_t block = 0; block < count; ++block)
          sha::Scalar(expected, input.data() + offset + block * 64, 1);
        compressor(actual, input.data() + offset, count);
        EXPECT_EQ(actual, expected) << offset << " " << count;
      }
    }
  }
}

TEST(Sha256, IncrementalCopiesAndPaddingMatchScalarAcrossEverySplit) {
  for (std::size_t length :
       {0U, 1U, 55U, 56U, 63U, 64U, 65U, 119U, 120U, 127U, 128U, 129U, 511U, 1024U}) {
    for (std::size_t offset : {0U, 1U, 7U, 15U}) {
      std::vector<std::byte> storage(length + offset);
      for (std::size_t i = 0; i < storage.size(); ++i)
        storage[i] = static_cast<std::byte>((i * 131 + length) % 256);
      const auto message = std::span<const std::byte>(storage).subspan(offset);
      const auto expected = ScalarDigest(message);
      EXPECT_EQ(llmp::base::Sha256().Update(message).Finish(), expected);
      for (std::size_t split = 0; split <= length; ++split) {
        llmp::base::Sha256 prefix;
        prefix.Update(message.first(split));
        auto checkpoint = prefix;
        prefix.Update(message.subspan(split));
        for (auto byte : message.subspan(split)) {
          checkpoint.Update(std::span(&byte, 1));
          checkpoint.Update(std::span<const std::byte>());
        }
        EXPECT_EQ(prefix.Finish(), expected) << length << " " << offset << " " << split;
        EXPECT_EQ(checkpoint.Finish(), expected) << length << " " << offset << " " << split;
      }
    }
  }
}

TEST(Xxh3, MatchesOfficialTestVectorsAcrossAllLengthTiers) {
  std::vector<std::uint8_t> data(4096);
  for (std::size_t i = 0; i < data.size(); ++i) {
    data[i] = static_cast<std::uint8_t>(i * 2654435761U);
  }

  struct Vector {
    std::size_t len;
    std::uint64_t h64;
    std::string_view hex128;
  };

  const std::vector<Vector> test_vectors = {
      {0, 0x2d06800538d394c2ULL, "99aa06d3014798d86001c324468d497f"},
      {1, 0xc44bdff4074eecdbULL, "a6cd5e9392000f6ac44bdff4074eecdb"},
      {2, 0xb857861c985443c3ULL, "885b26d8c1deb1cbb857861c985443c3"},
      {3, 0xe7a0b893acc4c816ULL, "47e1b9edc67a36c4e7a0b893acc4c816"},
      {4, 0x6dfdaf466aba9921ULL, "fc2c597f483b5db02c62df96ca425cbf"},
      {8, 0x2750a284f571fd64ULL, "4302ee0e0d2fa3b236e456cd78ea167c"},
      {9, 0x0096478f0ea7546cULL, "bc763ae76e553fd5aa8b635adbdf130a"},
      {16, 0x549372e2d807a4d7ULL, "6f0a46180222d72a9f42eaf00655d70d"},
      {17, 0x102159dcd91c46edULL, "815a637ae7c9077ff4693a1ce6a2d568"},
      {64, 0x4850eb2c223669c8ULL, "982015b40cdcc0bd8dcac0a3040ca7cc"},
      {128, 0x7d7621117bd16302ULL, "728962de1927fe8405303d4ea82a9a8a"},
      {129, 0xb8c9e51cf6d3cc26ULL, "e20e5119511882ddaf306c5820d7e038"},
      {240, 0x07049e1af92dea00ULL, "bdc817a2ac5c3aba9312983d19816002"},
      {241, 0xa1c346f69bc74726ULL, "0ab7c6eca9511744a1c346f69bc74726"},
      {1024, 0x254cff95981830a8ULL, "4a0c3500bb63da8c254cff95981830a8"},
      {2048, 0x84edd8304ea758aeULL, "3bdc2bd51a4676d984edd8304ea758ae"},
      {4096, 0x5667cd2f59106bffULL, "973b17278ca5de915667cd2f59106bff"},
  };

  for (const auto& tv : test_vectors) {
    const auto span = std::as_bytes(std::span(data.data(), tv.len));
    EXPECT_EQ(llmp::base::Xxh3_64(span), tv.h64) << "len=" << tv.len;
    const auto digest = llmp::base::Xxh3_128(span);
    EXPECT_EQ(llmp::base::ToHex(digest), tv.hex128) << "len=" << tv.len;
  }
}

TEST(Xxh3, MatchesOfficialSanityBufferVectors) {
  // xxHash sanity buffer generator (XSUM_fillTestBuffer: byteGen = PRIME32,
  // buf[i] = byteGen >> 56, byteGen *= PRIME64), verified against upstream libxxhash 0.8.3.
  constexpr std::uint64_t kSanityPrime32 = 2654435761ULL;
  constexpr std::uint64_t kSanityPrime64 = 11400714785074694797ULL;
  std::vector<std::uint8_t> sanity(2243);
  std::uint64_t byte_gen = kSanityPrime32;
  for (std::size_t i = 0; i < sanity.size(); ++i) {
    sanity[i] = static_cast<std::uint8_t>(byte_gen >> 56U);
    byte_gen *= kSanityPrime64;
  }

  struct SanityVector {
    std::size_t len;
    std::uint64_t h64;
    std::string_view hex128;
  };

  const std::vector<SanityVector> sanity_vectors = {
      {0, 0x2d06800538d394c2ULL, "99aa06d3014798d86001c324468d497f"},
      {1, 0xc44bdff4074eecdbULL, "a6cd5e9392000f6ac44bdff4074eecdb"},
      {4, 0xe5dc74bc51848a51ULL, "970d585ac632bf8e2e7d8d6876a39fe9"},
      {6, 0x27b56a84cd2d7325ULL, "082afe0b8162d12a3e7039bdda43cfc6"},
      {9, 0x14d5001c15dd3f2bULL, "564ef6078950d457ed7ccbc501eb7501"},
      {14, 0x1ac0bbda2b9fcf03ULL, "b2623398aa0bda1e352b80797cda6247"},
      {16, 0x981b17d36c7498c9ULL, "c68c368ecf8a9c05562980258a998629"},
      {17, 0x796f5acd3a60f862ULL, "955fa78643ed3669abbc12d11973d7db"},
      {64, 0x9cb48487720ec49dULL, "6d90e81a9b0fd622efdb6a44690721a9"},
      {65, 0xfd81aac4bebc3883ULL, "6c074d65e54db85afe2f650fa500ec6e"},
      {128, 0xfcff24126754d861ULL, "39992220e045260aebb15e34a7fb5ab1"},
      {129, 0x98f1b0a679a2ca29ULL, "03815fc91f1b30b686c9e3bc8f0a3b5c"},
      {222, 0xb9163b558664d356ULL, "337e09641b948717f1aebd597cec6b3a"},
      {240, 0x81c3c2b67f568ccfULL, "aa4202daa2769dc85c9aae94c8ebe5a0"},
      {241, 0xc5a639ecd2030e5eULL, "99a80ecf0ecfc647c5a639ecd2030e5e"},
      {512, 0x617e49599013cb6bULL, "18d2d110dcc9bca1617e49599013cb6b"},
      {1024, 0xdd85c9b5c1109c5cULL, "0d30d24071c64c57dd85c9b5c1109c5c"},
      {2048, 0xdd59e2c3a5f038e0ULL, "f736557fd47073a5dd59e2c3a5f038e0"},
      {2243, 0xfdd97ddf7a83e7a9ULL, "13530813b1eec8c4fdd97ddf7a83e7a9"},
  };

  for (const auto& sv : sanity_vectors) {
    const auto span = std::as_bytes(std::span(sanity.data(), sv.len));
    EXPECT_EQ(llmp::base::Xxh3_64(span), sv.h64) << "sanity len=" << sv.len;
    EXPECT_EQ(llmp::base::ToHex(llmp::base::Xxh3_128(span)), sv.hex128) << "sanity len=" << sv.len;
  }
}

TEST(Xxh3, StreamingMatchesOneShotAcrossChunkBoundaries) {
  std::vector<std::uint8_t> data(4096);
  for (std::size_t i = 0; i < data.size(); ++i) {
    data[i] = static_cast<std::uint8_t>(i * 2654435761U);
  }

  const std::vector<std::size_t> chunk_sizes = {1, 7, 16, 63, 64, 65, 240, 241, 1024};
  const std::vector<std::size_t> test_lengths = {
      0,   1,   2,   3,   4,   8,   9,   15,  16,  17,  31,  32,   33,   63,   64,   65,
      127, 128, 129, 239, 240, 241, 255, 256, 257, 511, 512, 1023, 1024, 1025, 2048, 4096};

  for (std::size_t chunk : chunk_sizes) {
    for (std::size_t len : test_lengths) {
      const auto full_span = std::as_bytes(std::span(data.data(), len));
      const auto expected_64 = llmp::base::Xxh3_64(full_span);
      const auto expected_128 = llmp::base::Xxh3_128(full_span);

      llmp::base::Xxh3 s64;
      llmp::base::Xxh3 s128;
      std::size_t offset = 0;
      while (offset < len) {
        std::size_t take = std::min(chunk, len - offset);
        const auto chunk_span = std::as_bytes(std::span(data.data() + offset, take));
        s64.Update(chunk_span);
        s128.Update(chunk_span);
        offset += take;
      }
      EXPECT_EQ(s64.Finish64(), expected_64) << "chunk=" << chunk << " len=" << len;
      EXPECT_EQ(s128.Finish(), expected_128) << "chunk=" << chunk << " len=" << len;
    }
  }
}

}  // namespace
