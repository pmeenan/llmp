// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Async grammar compiler with a byte-bounded LRU compile cache (slice M5-07a).
//
// Compiles JSON-object, JSON-schema, and strict-tool-argument grammars on
// dedicated background worker threads so neither the HTTP event loop nor the
// GPU step loop ever blocks on grammar compilation. Compiled grammars are
// cached across vocabularies in a byte-bounded LRU cache keyed by
// (vocab_digest, kind, canonical_schema_json, strict_mode, any_whitespace).

#ifndef LLMP_GRAMMAR_COMPILER_H_
#define LLMP_GRAMMAR_COMPILER_H_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string>

#include "grammar/error.h"
#include "grammar/schema_validator.h"
#include "grammar/tokenizer_adapter.h"

namespace llmp::grammar {

enum class GrammarKind : std::uint8_t {
  kJsonObject,
  kJsonSchema,
  kStrictToolArguments,
  kEbnf,
  kRegex,
};

std::optional<std::string> CheckedEbnf(std::string_view source, bool regex);

struct GrammarSpec {
  GrammarKind kind = GrammarKind::kJsonObject;
  // Schema JSON, regex source or normalized EBNF. Ignored for kJsonObject.
  std::string schema_json;
  // Strict mode disallows extra properties/items; always enforced for
  // kStrictToolArguments.
  bool strict_mode = true;
  bool any_whitespace = true;
};

struct CompilerConfig {
  // Byte budget for the LRU compile cache (default: 64 MiB).
  std::size_t max_cache_bytes = std::size_t{64} << 20U;
  // Number of background worker threads executing queued compile jobs.
  std::size_t worker_threads = 1;
  // Per-compile internal parallelism passed to XGrammar's compiler.
  int compile_threads = 2;
  // Limits enforced on untrusted JSON Schema inputs.
  SchemaLimits schema_limits;
};

struct CacheStats {
  std::size_t entries = 0;
  std::size_t bytes = 0;
  std::size_t max_bytes = 0;
  std::size_t cached_vocabularies = 0;
  std::uint64_t hits = 0;
  std::uint64_t misses = 0;
  std::uint64_t evictions = 0;
  std::uint64_t compilations = 0;
  std::uint64_t cancellations = 0;
};

// Move-only handle to an immutable compiled grammar. Multiple GrammarMatchers
// can be created from the same compiled grammar (via Clone() or by passing
// const CompiledGrammarHandle&).
class CompiledGrammarHandle {
 public:
  CompiledGrammarHandle(CompiledGrammarHandle&&) noexcept;
  CompiledGrammarHandle& operator=(CompiledGrammarHandle&&) noexcept;
  CompiledGrammarHandle(const CompiledGrammarHandle&) = delete;
  CompiledGrammarHandle& operator=(const CompiledGrammarHandle&) = delete;
  ~CompiledGrammarHandle();

  CompiledGrammarHandle Clone() const;
  std::int32_t vocab_size() const;
  std::size_t memory_bytes() const;
  std::string_view canonical_schema() const;
  bool strict_mode() const;

  struct Impl;
  const std::shared_ptr<const Impl>& impl() const { return impl_; }

 private:
  friend class CompileHandle;
  friend class GrammarCompiler;
  explicit CompiledGrammarHandle(std::shared_ptr<const Impl> impl);
  std::shared_ptr<const Impl> impl_;
};

// Move-only asynchronous compilation handle supporting non-blocking polling,
// blocking/timed waits, and cooperative cancellation.
class CompileHandle {
 public:
  CompileHandle(CompileHandle&&) noexcept;
  CompileHandle& operator=(CompileHandle&&) noexcept;
  CompileHandle(const CompileHandle&) = delete;
  CompileHandle& operator=(const CompileHandle&) = delete;
  ~CompileHandle();

  bool IsReady() const;
  void Cancel();
  std::expected<CompiledGrammarHandle, Error> Wait();
  std::optional<std::expected<CompiledGrammarHandle, Error>> WaitFor(
      std::chrono::milliseconds timeout);
  std::optional<std::expected<CompiledGrammarHandle, Error>> TryTake();

  struct State;

 private:
  friend class GrammarCompiler;
  explicit CompileHandle(std::shared_ptr<State> state);
  std::shared_ptr<State> state_;
};

// Move-only async grammar compiler and byte-bounded LRU compile cache.
class GrammarCompiler {
 public:
  explicit GrammarCompiler(CompilerConfig config = {});
  GrammarCompiler(GrammarCompiler&&) noexcept;
  GrammarCompiler& operator=(GrammarCompiler&&) noexcept;
  GrammarCompiler(const GrammarCompiler&) = delete;
  GrammarCompiler& operator=(const GrammarCompiler&) = delete;
  ~GrammarCompiler();

  // Submits a grammar compilation asynchronously. Schema validation runs
  // upfront; cache hits return an immediately ready handle with zero queueing.
  CompileHandle CompileAsync(const VocabularyAdapter& vocab, const GrammarSpec& spec);

  // Convenience synchronous wrapper around CompileAsync(...).Wait().
  std::expected<CompiledGrammarHandle, Error> Compile(const VocabularyAdapter& vocab,
                                                      const GrammarSpec& spec);

  void ClearCache();
  CacheStats Stats() const;
  std::size_t CacheMemoryBytes() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace llmp::grammar

#endif  // LLMP_GRAMMAR_COMPILER_H_
