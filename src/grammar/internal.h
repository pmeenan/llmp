// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Private implementation structs shared between src/grammar/ translation units.

#ifndef LLMP_GRAMMAR_INTERNAL_H_
#define LLMP_GRAMMAR_INTERNAL_H_

#include <xgrammar/compiler.h>
#include <xgrammar/tokenizer_info.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "grammar/compiler.h"
#include "grammar/tokenizer_adapter.h"

namespace llmp::grammar {

// Prepares a canonical JSON Schema for XGrammar: rewrites `pattern` strings
// into whole-string regexes matching JSON Schema substring/anchor semantics and
// materializes `required` property names absent from `properties`.
std::string PrepareSchemaForXGrammar(std::string_view canonical_schema);

struct VocabularyAdapter::Impl {
  xgrammar::TokenizerInfo tokenizer_info;
  std::int32_t vocab_size = 0;
  std::string vocab_digest;
  std::vector<std::int32_t> stop_token_ids;
  std::size_t memory_bytes = 0;

  explicit Impl(xgrammar::TokenizerInfo info, std::int32_t size, std::string digest,
                std::vector<std::int32_t> stops, std::size_t bytes)
      : tokenizer_info(std::move(info)),
        vocab_size(size),
        vocab_digest(std::move(digest)),
        stop_token_ids(std::move(stops)),
        memory_bytes(bytes) {}
};

struct CompiledGrammarHandle::Impl {
  xgrammar::CompiledGrammar compiled;
  std::shared_ptr<const VocabularyAdapter::Impl> vocab;
  std::size_t memory_bytes = 0;
  std::shared_ptr<const std::string> canonical_schema;
  bool strict_mode = true;

  Impl(xgrammar::CompiledGrammar cg, std::shared_ptr<const VocabularyAdapter::Impl> v,
       std::size_t bytes, std::shared_ptr<const std::string> schema = {}, bool strict = true)
      : compiled(std::move(cg)),
        vocab(std::move(v)),
        memory_bytes(bytes),
        canonical_schema(std::move(schema)),
        strict_mode(strict) {}
};

}  // namespace llmp::grammar

#endif  // LLMP_GRAMMAR_INTERNAL_H_
