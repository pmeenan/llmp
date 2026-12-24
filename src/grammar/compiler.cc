// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "grammar/compiler.h"

#include <xgrammar/compiler.h>
#include <xgrammar/grammar.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "base/json.h"
#include "grammar/internal.h"
#include "grammar/schema_validator.h"

namespace llmp::grammar {
namespace {

struct VocabKey {
  std::string vocab_digest;
  std::vector<std::int32_t> stop_token_ids;

  bool operator==(const VocabKey&) const = default;

  std::size_t KeyBytes() const {
    return sizeof(VocabKey) + vocab_digest.capacity() +
           stop_token_ids.capacity() * sizeof(std::int32_t);
  }
};

struct VocabKeyHash {
  std::size_t operator()(const VocabKey& k) const noexcept {
    std::size_t h = std::hash<std::string>{}(k.vocab_digest);
    auto mix = [&](std::size_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6U) + (h >> 2U); };
    mix(k.stop_token_ids.size());
    for (std::int32_t id : k.stop_token_ids) {
      mix(static_cast<std::size_t>(static_cast<std::uint32_t>(id)));
    }
    return h;
  }
};

struct CacheKey {
  std::string vocab_digest;
  GrammarKind kind = GrammarKind::kJsonObject;
  std::shared_ptr<const std::string> canonical_schema;
  bool strict_mode = true;
  bool any_whitespace = true;

  std::string_view canonical_schema_view() const noexcept {
    return canonical_schema ? std::string_view(*canonical_schema) : std::string_view{};
  }

  bool operator==(const CacheKey& other) const noexcept {
    return vocab_digest == other.vocab_digest && kind == other.kind &&
           strict_mode == other.strict_mode && any_whitespace == other.any_whitespace &&
           canonical_schema_view() == other.canonical_schema_view();
  }

  std::size_t SchemaBytes() const noexcept {
    return canonical_schema ? (sizeof(std::string) + canonical_schema->capacity()) : 0U;
  }

  std::size_t ShallowKeyBytes() const noexcept {
    return sizeof(CacheKey) + vocab_digest.capacity();
  }
};

struct CacheKeyHash {
  std::size_t operator()(const CacheKey& k) const noexcept {
    std::size_t h = std::hash<std::string>{}(k.vocab_digest);
    auto mix = [&](std::size_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6U) + (h >> 2U); };
    mix(static_cast<std::size_t>(k.kind));
    mix(std::hash<std::string_view>{}(k.canonical_schema_view()));
    mix(k.strict_mode ? 1U : 0U);
    mix(k.any_whitespace ? 1U : 0U);
    return h;
  }
};

}  // namespace

// -------------------- CompiledGrammarHandle --------------------

CompiledGrammarHandle::CompiledGrammarHandle(std::shared_ptr<const Impl> impl)
    : impl_(std::move(impl)) {}
CompiledGrammarHandle::CompiledGrammarHandle(CompiledGrammarHandle&&) noexcept = default;
CompiledGrammarHandle& CompiledGrammarHandle::operator=(CompiledGrammarHandle&&) noexcept = default;
CompiledGrammarHandle::~CompiledGrammarHandle() = default;

CompiledGrammarHandle CompiledGrammarHandle::Clone() const { return CompiledGrammarHandle(impl_); }

std::int32_t CompiledGrammarHandle::vocab_size() const {
  return (impl_ && impl_->vocab) ? impl_->vocab->vocab_size : 0;
}

std::size_t CompiledGrammarHandle::memory_bytes() const { return impl_ ? impl_->memory_bytes : 0; }

std::string_view CompiledGrammarHandle::canonical_schema() const {
  return (impl_ && impl_->canonical_schema) ? std::string_view(*impl_->canonical_schema)
                                            : std::string_view{};
}

bool CompiledGrammarHandle::strict_mode() const { return impl_ ? impl_->strict_mode : true; }

// -------------------- CompileHandle --------------------

struct CompileHandle::State {
  std::mutex mutex;
  std::condition_variable cv;
  bool ready = false;
  std::atomic<bool> cancelled{false};
  std::optional<std::expected<std::shared_ptr<const CompiledGrammarHandle::Impl>, Error>> result;
};

CompileHandle::CompileHandle(std::shared_ptr<State> state) : state_(std::move(state)) {}
CompileHandle::CompileHandle(CompileHandle&&) noexcept = default;
CompileHandle& CompileHandle::operator=(CompileHandle&&) noexcept = default;
CompileHandle::~CompileHandle() {
  if (state_) {
    state_->cancelled.store(true, std::memory_order_release);
  }
}

bool CompileHandle::IsReady() const {
  if (!state_) return true;
  std::lock_guard<std::mutex> lock(state_->mutex);
  return state_->ready;
}

void CompileHandle::Cancel() {
  if (!state_) return;
  state_->cancelled.store(true, std::memory_order_release);
  std::lock_guard<std::mutex> lock(state_->mutex);
  if (!state_->ready) {
    state_->result =
        std::unexpected(Error{.code = ErrorCode::kCancelled, .message = "compilation cancelled"});
    state_->ready = true;
    state_->cv.notify_all();
  }
}

std::expected<CompiledGrammarHandle, Error> CompileHandle::Wait() {
  if (!state_) {
    return std::unexpected(
        Error{.code = ErrorCode::kInvalidArgument, .message = "empty compile handle"});
  }
  std::unique_lock<std::mutex> lock(state_->mutex);
  state_->cv.wait(lock, [&] { return state_->ready; });
  if (!state_->result.has_value()) {
    return std::unexpected(
        Error{.code = ErrorCode::kInvalidArgument, .message = "compile result already taken"});
  }
  auto res = std::move(*state_->result);
  state_->result.reset();
  if (!res) {
    return std::unexpected(std::move(res.error()));
  }
  return CompiledGrammarHandle(std::move(*res));
}

std::optional<std::expected<CompiledGrammarHandle, Error>> CompileHandle::WaitFor(
    std::chrono::milliseconds timeout) {
  if (!state_) {
    return std::unexpected(
        Error{.code = ErrorCode::kInvalidArgument, .message = "empty compile handle"});
  }
  std::unique_lock<std::mutex> lock(state_->mutex);
  if (!state_->cv.wait_for(lock, timeout, [&] { return state_->ready; })) {
    return std::nullopt;
  }
  if (!state_->result.has_value()) {
    return std::unexpected(
        Error{.code = ErrorCode::kInvalidArgument, .message = "compile result already taken"});
  }
  auto res = std::move(*state_->result);
  state_->result.reset();
  if (!res) {
    return std::unexpected(std::move(res.error()));
  }
  return CompiledGrammarHandle(std::move(*res));
}

std::optional<std::expected<CompiledGrammarHandle, Error>> CompileHandle::TryTake() {
  if (!state_) {
    return std::unexpected(
        Error{.code = ErrorCode::kInvalidArgument, .message = "empty compile handle"});
  }
  std::lock_guard<std::mutex> lock(state_->mutex);
  if (!state_->ready) {
    return std::nullopt;
  }
  if (!state_->result.has_value()) {
    return std::unexpected(
        Error{.code = ErrorCode::kInvalidArgument, .message = "compile result already taken"});
  }
  auto res = std::move(*state_->result);
  state_->result.reset();
  if (!res) {
    return std::unexpected(std::move(res.error()));
  }
  return CompiledGrammarHandle(std::move(*res));
}

// -------------------- GrammarCompiler --------------------

struct GrammarCompiler::Impl {
  struct SharedVocabEntry {
    std::shared_ptr<const VocabularyAdapter::Impl> vocab;
    std::size_t ref_count = 0;
    std::size_t memory_bytes = 0;
  };

  struct CacheEntry {
    CacheKey key;
    VocabKey vocab_key;
    std::shared_ptr<const CompiledGrammarHandle::Impl> value;
    std::size_t entry_bytes = 0;
  };

  struct CompileJob {
    CacheKey key;
    VocabKey vocab_key;
    std::shared_ptr<const VocabularyAdapter::Impl> vocab;
    std::shared_ptr<CompileHandle::State> state;
  };

  explicit Impl(CompilerConfig cfg) : config(std::move(cfg)) {
    const std::size_t n_workers = std::max<std::size_t>(1, config.worker_threads);
    if (config.compile_threads < 1) {
      config.compile_threads = 1;
    }
    workers.reserve(n_workers);
    for (std::size_t i = 0; i < n_workers; ++i) {
      workers.emplace_back([this] { WorkerLoop(); });
    }
  }

  ~Impl() {
    {
      std::lock_guard<std::mutex> lock(mutex);
      shutdown = true;
      while (!queue.empty()) {
        auto job = std::move(queue.front());
        queue.pop_front();
        std::lock_guard<std::mutex> slock(job.state->mutex);
        if (!job.state->ready) {
          job.state->result = std::unexpected(Error{
              .code = ErrorCode::kCancelled,
              .message = "compiler shutting down",
          });
          job.state->ready = true;
          job.state->cv.notify_all();
        }
      }
    }
    queue_cv.notify_all();
    for (std::thread& t : workers) {
      if (t.joinable()) {
        t.join();
      }
    }
  }

  std::shared_ptr<const CompiledGrammarHandle::Impl> CacheGetLocked(const CacheKey& key) {
    auto it = cache_index.find(key);
    if (it == cache_index.end()) {
      return nullptr;
    }
    lru.splice(lru.begin(), lru, it->second);
    ++stats_hits;
    return it->second->value;
  }

  std::shared_ptr<const VocabularyAdapter::Impl> CanonicalizeVocabLocked(
      const VocabKey& vocab_key, const std::shared_ptr<const VocabularyAdapter::Impl>& incoming) {
    if (auto it = cached_vocabs.find(vocab_key); it != cached_vocabs.end() && it->second.vocab) {
      return it->second.vocab;
    }
    if (auto it = active_vocabs.find(vocab_key); it != active_vocabs.end()) {
      if (auto shared = it->second.lock()) {
        return shared;
      }
      active_vocabs.erase(it);
    }
    active_vocabs.emplace(vocab_key, incoming);
    return incoming;
  }

  void CachePutLocked(const CacheKey& key, const VocabKey& vocab_key,
                      const std::shared_ptr<const CompiledGrammarHandle::Impl>& value) {
    // One immutable canonical_schema string is shared across the handle, LRU
    // entry, and hash index; charge its heap allocation once plus the shallow
    // key/index metadata.
    const std::size_t schema_bytes = key.SchemaBytes();
    const std::size_t shallow_key_bytes = key.ShallowKeyBytes();
    const std::size_t vocab_key_bytes = vocab_key.KeyBytes();
    if (config.max_cache_bytes == 0 || value->memory_bytes > config.max_cache_bytes) {
      return;
    }
    const std::size_t remaining_after_val = config.max_cache_bytes - value->memory_bytes;
    if (schema_bytes > remaining_after_val) {
      return;
    }
    const std::size_t key_overhead = 2U * shallow_key_bytes + vocab_key_bytes;
    if (key_overhead > remaining_after_val - schema_bytes) {
      return;
    }
    const std::size_t entry_bytes = value->memory_bytes + schema_bytes + key_overhead;
    const std::size_t vocab_mem = value->vocab ? value->vocab->memory_bytes : 0;
    if (vocab_mem > config.max_cache_bytes ||
        vocab_key_bytes > config.max_cache_bytes - vocab_mem) {
      return;
    }
    const std::size_t vocab_bytes = vocab_mem + vocab_key_bytes;
    if (entry_bytes > config.max_cache_bytes - vocab_bytes) {
      // Even as the sole cached entry with its vocabulary, this exceeds the budget.
      return;
    }

    if (auto it = cache_index.find(key); it != cache_index.end()) {
      cache_bytes -= it->second->entry_bytes;
      it->second->value = value;
      it->second->entry_bytes = entry_bytes;
      cache_bytes += entry_bytes;
      lru.splice(lru.begin(), lru, it->second);
    } else {
      auto vit = cached_vocabs.find(vocab_key);
      if (vit != cached_vocabs.end()) {
        ++vit->second.ref_count;
      } else {
        cached_vocabs.emplace(vocab_key, SharedVocabEntry{
                                             .vocab = value->vocab,
                                             .ref_count = 1,
                                             .memory_bytes = vocab_bytes,
                                         });
        cache_bytes += vocab_bytes;
      }
      lru.push_front(CacheEntry{
          .key = key,
          .vocab_key = vocab_key,
          .value = value,
          .entry_bytes = entry_bytes,
      });
      cache_index.emplace(lru.front().key, lru.begin());
      cache_bytes += entry_bytes;
    }
    while (cache_bytes > config.max_cache_bytes && !lru.empty()) {
      const CacheEntry& victim = lru.back();
      cache_bytes -= victim.entry_bytes;
      if (auto vit = cached_vocabs.find(victim.vocab_key); vit != cached_vocabs.end()) {
        if (vit->second.ref_count <= 1) {
          cache_bytes -= vit->second.memory_bytes;
          cached_vocabs.erase(vit);
        } else {
          --vit->second.ref_count;
        }
      }
      cache_index.erase(victim.key);
      lru.pop_back();
      ++stats_evictions;
    }
  }

  std::expected<std::shared_ptr<const CompiledGrammarHandle::Impl>, Error> ExecuteCompile(
      const CompileJob& job) const {
    xgrammar::GrammarCompiler xg_compiler(job.vocab->tokenizer_info, config.compile_threads,
                                          /*cache_enabled=*/false);
    if (job.key.kind == GrammarKind::kJsonObject) {
      auto compiled = xg_compiler.CompileBuiltinJSONGrammar();
      const std::size_t mem = std::max<std::size_t>(1, compiled.MemorySizeBytes());
      return std::make_shared<const CompiledGrammarHandle::Impl>(std::move(compiled), job.vocab,
                                                                 mem);
    }

    if (job.key.kind == GrammarKind::kEbnf || job.key.kind == GrammarKind::kRegex) {
      // CompileRegex in the pinned version lowers to recursive productions.
      // The Regex macro instead constructs a single automaton.
      std::string macro;
      if (job.key.kind == GrammarKind::kRegex) {
        macro = "root ::= Regex(";
        base::json::AppendQuoted(*job.key.canonical_schema, macro);
        macro += ")";
      }
      auto compiled = xg_compiler.CompileGrammar(
          xgrammar::Grammar::FromEBNF(macro.empty() ? *job.key.canonical_schema : macro));
      const auto mem = std::max<std::size_t>(1, compiled.MemorySizeBytes());
      return std::make_shared<const CompiledGrammarHandle::Impl>(std::move(compiled), job.vocab,
                                                                 mem);
    }
    const std::string xg_schema = PrepareSchemaForXGrammar(job.key.canonical_schema_view());
    auto maybe_grammar = xgrammar::Grammar::TryFromJSONSchema(
        xg_schema, job.key.any_whitespace, /*indent=*/std::nullopt,
        /*separators=*/std::nullopt, job.key.strict_mode);
    if (std::holds_alternative<std::string>(maybe_grammar)) {
      return std::unexpected(Error{
          .code = ErrorCode::kCompileFailed,
          .message = std::get<std::string>(std::move(maybe_grammar)),
      });
    }
    auto compiled =
        xg_compiler.CompileGrammar(std::get<xgrammar::Grammar>(std::move(maybe_grammar)));
    const std::size_t mem = std::max<std::size_t>(1, compiled.MemorySizeBytes());
    return std::make_shared<const CompiledGrammarHandle::Impl>(
        std::move(compiled), job.vocab, mem, job.key.canonical_schema, job.key.strict_mode);
  }

  void WorkerLoop() {
    while (true) {
      CompileJob job;
      {
        std::unique_lock<std::mutex> lock(mutex);
        queue_cv.wait(lock, [this] { return shutdown || !queue.empty(); });
        if (shutdown && queue.empty()) {
          return;
        }
        job = std::move(queue.front());
        queue.pop_front();
        if (job.state->cancelled.load(std::memory_order_acquire)) {
          ++stats_cancellations;
          continue;
        }
        // Re-check cache in case an identical job just finished.
        if (auto cached = CacheGetLocked(job.key); cached != nullptr) {
          lock.unlock();
          std::lock_guard<std::mutex> slock(job.state->mutex);
          if (!job.state->ready) {
            job.state->result = std::move(cached);
            job.state->ready = true;
            job.state->cv.notify_all();
          }
          continue;
        }
        ++stats_compilations;
      }

      auto compiled = ExecuteCompile(job);

      if (job.state->cancelled.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(mutex);
        ++stats_cancellations;
        continue;
      }

      if (compiled.has_value()) {
        std::lock_guard<std::mutex> lock(mutex);
        CachePutLocked(job.key, job.vocab_key, *compiled);
      }

      {
        std::lock_guard<std::mutex> slock(job.state->mutex);
        if (!job.state->ready) {
          job.state->result = std::move(compiled);
          job.state->ready = true;
          job.state->cv.notify_all();
        }
      }
    }
  }

  CompilerConfig config;
  mutable std::mutex mutex;
  std::condition_variable queue_cv;
  bool shutdown = false;
  std::deque<CompileJob> queue;
  std::list<CacheEntry> lru;
  std::unordered_map<CacheKey, std::list<CacheEntry>::iterator, CacheKeyHash> cache_index;
  std::unordered_map<VocabKey, SharedVocabEntry, VocabKeyHash> cached_vocabs;
  std::unordered_map<VocabKey, std::weak_ptr<const VocabularyAdapter::Impl>, VocabKeyHash>
      active_vocabs;
  std::size_t cache_bytes = 0;
  std::uint64_t stats_hits = 0;
  std::uint64_t stats_misses = 0;
  std::uint64_t stats_evictions = 0;
  std::uint64_t stats_compilations = 0;
  std::uint64_t stats_cancellations = 0;
  std::vector<std::thread> workers;
};

GrammarCompiler::GrammarCompiler(CompilerConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))) {}
GrammarCompiler::GrammarCompiler(GrammarCompiler&&) noexcept = default;
GrammarCompiler& GrammarCompiler::operator=(GrammarCompiler&&) noexcept = default;
GrammarCompiler::~GrammarCompiler() = default;

CompileHandle GrammarCompiler::CompileAsync(const VocabularyAdapter& vocab,
                                            const GrammarSpec& spec) {
  auto state = std::make_shared<CompileHandle::State>();
  if (!impl_) {
    state->result =
        std::unexpected(Error{.code = ErrorCode::kInvalidArgument, .message = "compiler is empty"});
    state->ready = true;
    return CompileHandle(std::move(state));
  }
  if (!vocab.impl()) {
    state->result = std::unexpected(
        Error{.code = ErrorCode::kInvalidVocabulary, .message = "vocabulary adapter is empty"});
    state->ready = true;
    return CompileHandle(std::move(state));
  }

  CacheKey key;
  key.vocab_digest = std::string(vocab.vocab_digest());
  key.kind = spec.kind;
  key.strict_mode = (spec.kind == GrammarKind::kStrictToolArguments) ? true : spec.strict_mode;
  key.any_whitespace = spec.any_whitespace;

  if (spec.kind == GrammarKind::kEbnf || spec.kind == GrammarKind::kRegex) {
    auto checked = CheckedEbnf(spec.schema_json, spec.kind == GrammarKind::kRegex);
    if (!checked || checked->size() > impl_->config.schema_limits.max_bytes) {
      state->result =
          std::unexpected(Error{.code = ErrorCode::kInvalidArgument, .message = "invalid grammar"});
      state->ready = true;
      return CompileHandle(std::move(state));
    }
    key.canonical_schema = std::make_shared<const std::string>(std::move(*checked));
  }
  if (spec.kind == GrammarKind::kJsonSchema || spec.kind == GrammarKind::kStrictToolArguments) {
    auto validated = ValidateJsonSchema(spec.schema_json, impl_->config.schema_limits);
    if (!validated) {
      state->result = std::unexpected(std::move(validated.error()));
      state->ready = true;
      return CompileHandle(std::move(state));
    }
    validated->canonical_json.shrink_to_fit();
    key.canonical_schema =
        std::make_shared<const std::string>(std::move(validated->canonical_json));
  }

  VocabKey vocab_key;
  vocab_key.vocab_digest = key.vocab_digest;
  vocab_key.stop_token_ids.assign(vocab.stop_token_ids().begin(), vocab.stop_token_ids().end());

  {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (auto cached = impl_->CacheGetLocked(key); cached != nullptr) {
      state->result = std::move(cached);
      state->ready = true;
      return CompileHandle(std::move(state));
    }
    ++impl_->stats_misses;
    auto shared_vocab = impl_->CanonicalizeVocabLocked(vocab_key, vocab.impl());
    impl_->queue.push_back(Impl::CompileJob{
        .key = std::move(key),
        .vocab_key = std::move(vocab_key),
        .vocab = std::move(shared_vocab),
        .state = state,
    });
  }
  impl_->queue_cv.notify_one();
  return CompileHandle(std::move(state));
}

std::expected<CompiledGrammarHandle, Error> GrammarCompiler::Compile(const VocabularyAdapter& vocab,
                                                                     const GrammarSpec& spec) {
  return CompileAsync(vocab, spec).Wait();
}

void GrammarCompiler::ClearCache() {
  if (!impl_) return;
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->lru.clear();
  impl_->cache_index.clear();
  impl_->cached_vocabs.clear();
  for (auto it = impl_->active_vocabs.begin(); it != impl_->active_vocabs.end();) {
    if (it->second.expired()) {
      it = impl_->active_vocabs.erase(it);
    } else {
      ++it;
    }
  }
  impl_->cache_bytes = 0;
}

CacheStats GrammarCompiler::Stats() const {
  if (!impl_) return {};
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return CacheStats{
      .entries = impl_->lru.size(),
      .bytes = impl_->cache_bytes,
      .max_bytes = impl_->config.max_cache_bytes,
      .cached_vocabularies = impl_->cached_vocabs.size(),
      .hits = impl_->stats_hits,
      .misses = impl_->stats_misses,
      .evictions = impl_->stats_evictions,
      .compilations = impl_->stats_compilations,
      .cancellations = impl_->stats_cancellations,
  };
}

std::size_t GrammarCompiler::CacheMemoryBytes() const { return Stats().bytes; }

}  // namespace llmp::grammar
