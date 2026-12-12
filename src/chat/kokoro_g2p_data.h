// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Kokoro-82M full English IPA lexicon tables (American and British English),
// generated into kokoro_g2p_data.cc by tools/gen-kokoro-lexicon from pinned
// hexgrad/misaki gold dictionaries (Apache-2.0). Each block holds sorted
// "word\tipa\n" records for binary-search + short linear-scan lookup with zero
// runtime allocations.

#ifndef LLMP_CHAT_KOKORO_G2P_DATA_H_
#define LLMP_CHAT_KOKORO_G2P_DATA_H_

#include <cstddef>
#include <span>
#include <string_view>

namespace llmp::chat::kokoro_data {

extern const std::span<const std::string_view> kUsLexiconBlocks;
extern const std::span<const std::string_view> kGbLexiconBlocks;
extern const std::size_t kUsLexiconCount;
extern const std::size_t kGbLexiconCount;

}  // namespace llmp::chat::kokoro_data

#endif  // LLMP_CHAT_KOKORO_G2P_DATA_H_
