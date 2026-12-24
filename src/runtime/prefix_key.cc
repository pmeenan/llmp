// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/prefix_key.h"

#include <algorithm>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

namespace llmp::runtime {

namespace {

void HashLengthPrefixed(base::Xxh3& h, std::string_view s) {
  const auto len = static_cast<std::uint64_t>(s.size());
  h.Update(std::as_bytes(std::span(&len, 1)));
  h.Update(s);
}

base::Xxh3Digest ComputeConditioningDigest(const std::vector<ConditioningInput>& conditioning,
                                           std::size_t start, std::size_t count) {
  std::vector<const ConditioningInput*> matching;
  for (const auto& c : conditioning) {
    if (c.position >= start && c.position < start + count) {
      matching.push_back(&c);
    }
  }
  std::ranges::sort(matching, [](const ConditioningInput* a, const ConditioningInput* b) {
    if (a->position != b->position) return a->position < b->position;
    return a->digest < b->digest;
  });
  base::Xxh3 h;
  h.Update("llmp.prefix.cond.v1");
  const auto cond_count = static_cast<std::uint64_t>(matching.size());
  h.Update(std::as_bytes(std::span(&cond_count, 1)));
  for (const auto* c : matching) {
    h.Update(std::as_bytes(std::span(&c->position, 1)));
    const auto d_len = static_cast<std::uint64_t>(c->digest.size());
    h.Update(std::as_bytes(std::span(&d_len, 1)));
    h.Update(c->digest);
  }
  return h.Finish();
}

}  // namespace

base::Xxh3Digest ComputePrefixDomainDigest(const PrefixDomain& domain) {
  base::Xxh3 h;
  h.Update("llmp.prefix.domain.v1");
  HashLengthPrefixed(h, domain.artifact_id);
  HashLengthPrefixed(h, domain.plan_id);
  return h.Finish();
}

std::vector<base::Xxh3Digest> ComputePrefixBlockChain(const PrefixDomain& domain,
                                                      std::span<const std::int32_t> tokens) {
  const std::size_t num_blocks = tokens.size() / kPrefixBlockTokens;
  if (num_blocks == 0) {
    return {};
  }
  const base::Xxh3Digest domain_digest = ComputePrefixDomainDigest(domain);
  std::vector<base::Xxh3Digest> chain;
  chain.reserve(num_blocks);

  base::Xxh3Digest parent = domain_digest;
  for (std::size_t b = 0; b < num_blocks; ++b) {
    base::Xxh3 h;
    h.Update("llmp.prefix.block.v1");
    h.Update(std::as_bytes(std::span(parent)));
    const auto b_u64 = static_cast<std::uint64_t>(b);
    h.Update(std::as_bytes(std::span(&b_u64, 1)));
    h.Update(std::as_bytes(tokens.subspan(b * kPrefixBlockTokens, kPrefixBlockTokens)));

    std::vector<const ConditioningInput*> matching;
    for (const auto& c : domain.conditioning) {
      if (c.position >= b * kPrefixBlockTokens && c.position < (b + 1) * kPrefixBlockTokens) {
        matching.push_back(&c);
      }
    }
    std::ranges::sort(matching, [](const ConditioningInput* x, const ConditioningInput* y) {
      if (x->position != y->position) return x->position < y->position;
      return x->digest < y->digest;
    });
    const auto cond_count = static_cast<std::uint64_t>(matching.size());
    h.Update(std::as_bytes(std::span(&cond_count, 1)));
    for (const auto* c : matching) {
      h.Update(std::as_bytes(std::span(&c->position, 1)));
      const auto d_len = static_cast<std::uint64_t>(c->digest.size());
      h.Update(std::as_bytes(std::span(&d_len, 1)));
      h.Update(c->digest);
    }

    parent = h.Finish();
    chain.push_back(parent);
  }
  return chain;
}

PrefixEndpointKey ComputePrefixEndpointKey(const PrefixDomain& domain,
                                           std::span<const std::int32_t> tokens,
                                           std::size_t endpoint_tokens) {
  PrefixEndpointKey key;
  if (endpoint_tokens == 0 || endpoint_tokens > tokens.size()) {
    return key;
  }
  key.domain_digest = ComputePrefixDomainDigest(domain);
  key.token_count = endpoint_tokens;

  const std::size_t r = endpoint_tokens % kPrefixBlockTokens;
  const std::size_t b = endpoint_tokens / kPrefixBlockTokens;

  const std::vector<base::Xxh3Digest> block_digests =
      ComputePrefixBlockChain(domain, tokens.first(endpoint_tokens));

  if (r == 0) {
    key.block_index = b - 1;
    key.parent_digest =
        (key.block_index == 0) ? key.domain_digest : block_digests[key.block_index - 1];
    key.endpoint_digest = block_digests[key.block_index];
    key.tail_count = 0;
    key.tail_tokens.fill(0);
    key.tail_conditioning_digest.fill(0);
  } else {
    key.block_index = b;
    key.parent_digest = (b == 0) ? key.domain_digest : block_digests[b - 1];
    key.tail_count = static_cast<std::uint8_t>(r);
    std::copy_n(tokens.data() + (b * kPrefixBlockTokens), r, key.tail_tokens.begin());
    std::fill(key.tail_tokens.begin() + static_cast<std::ptrdiff_t>(r), key.tail_tokens.end(), 0);
    key.tail_conditioning_digest =
        ComputeConditioningDigest(domain.conditioning, b * kPrefixBlockTokens, r);

    base::Xxh3 h;
    h.Update("llmp.prefix.tail.v1");
    h.Update(std::as_bytes(std::span(key.parent_digest)));
    const auto b_u64 = static_cast<std::uint64_t>(b);
    h.Update(std::as_bytes(std::span(&b_u64, 1)));
    h.Update(std::as_bytes(std::span(&key.tail_count, 1)));
    h.Update(std::as_bytes(tokens.subspan(b * kPrefixBlockTokens, r)));
    h.Update(std::as_bytes(std::span(key.tail_conditioning_digest)));
    key.endpoint_digest = h.Finish();
  }
  return key;
}

void PrefixBucketTable::Insert(const PrefixEndpointKey& key, std::uint64_t handle,
                               std::chrono::steady_clock::time_point now) {
  Insert(key, handle, now, now, 0);
}

void PrefixBucketTable::Insert(const PrefixEndpointKey& key, std::uint64_t handle,
                               std::chrono::steady_clock::time_point created,
                               std::chrono::steady_clock::time_point last_used,
                               std::uint64_t reuses) {
  if (key.token_count == 0) return;
  const base::Xxh3Digest& bucket_digest =
      (key.tail_count == 0) ? key.endpoint_digest : key.parent_digest;
  auto& bucket = buckets_[bucket_digest];
  for (auto& entry : bucket) {
    if (entry.key == key) {
      entry.handle = handle;
      entry.last_used = last_used;
      entry.reuses = reuses;
      return;
    }
  }
  bucket.push_back(PrefixEntry{
      .key = key,
      .handle = handle,
      .created = created,
      .last_used = last_used,
      .reuses = reuses,
  });
}

std::optional<PrefixLookupHit> PrefixBucketTable::LookupLongest(
    const PrefixDomain& domain, std::span<const std::int32_t> prompt_tokens,
    std::chrono::steady_clock::time_point now, std::chrono::steady_clock::duration retention) {
  if (prompt_tokens.size() <= 1) {
    return std::nullopt;
  }
  const std::size_t max_tokens = prompt_tokens.size() - 1;
  const std::size_t num_blocks = max_tokens / kPrefixBlockTokens;

  const base::Xxh3Digest domain_digest = ComputePrefixDomainDigest(domain);
  const std::vector<base::Xxh3Digest> block_digests =
      ComputePrefixBlockChain(domain, prompt_tokens);

  std::size_t bucket_probes = 0;

  for (std::size_t step = 0; step <= num_blocks; ++step) {
    const std::size_t b = num_blocks - step;
    const base::Xxh3Digest& probe_key = (b == 0) ? domain_digest : block_digests[b - 1];

    ++bucket_probes;
    auto it = buckets_.find(probe_key);
    if (it == buckets_.end()) {
      continue;
    }

    PrefixEntry* best_entry = nullptr;
    for (auto& entry : it->second) {
      if (entry.key.domain_digest != domain_digest) {
        continue;
      }
      if (entry.key.token_count > max_tokens) {
        continue;
      }
      if (entry.created > now || now - entry.last_used >= retention) {
        continue;
      }

      if (entry.key.tail_count == 0) {
        if (b > 0 && entry.key.block_index == b - 1 &&
            entry.key.endpoint_digest == block_digests[b - 1]) {
          if (best_entry == nullptr || entry.key.token_count > best_entry->key.token_count) {
            best_entry = &entry;
          }
        }
      } else {
        if (entry.key.block_index == b) {
          const std::size_t tail_count = entry.key.tail_count;
          if ((b * kPrefixBlockTokens) + tail_count <= prompt_tokens.size()) {
            const auto prompt_tail = prompt_tokens.subspan(b * kPrefixBlockTokens, tail_count);
            if (std::equal(prompt_tail.begin(), prompt_tail.end(), entry.key.tail_tokens.begin())) {
              const auto prompt_tail_cond = ComputeConditioningDigest(
                  domain.conditioning, b * kPrefixBlockTokens, tail_count);
              if (prompt_tail_cond == entry.key.tail_conditioning_digest) {
                if (best_entry == nullptr || entry.key.token_count > best_entry->key.token_count) {
                  best_entry = &entry;
                }
              }
            }
          }
        }
      }
    }

    if (best_entry != nullptr) {
      best_entry->last_used = now;
      ++best_entry->reuses;
      return PrefixLookupHit{
          .key = best_entry->key,
          .handle = best_entry->handle,
          .reuses = best_entry->reuses,
          .bucket_probes = bucket_probes,
      };
    }
  }

  return std::nullopt;
}

std::optional<PrefixLookupHit> PrefixBucketTable::FindLongest(
    const PrefixDomain& domain, std::span<const std::int32_t> prompt_tokens,
    std::chrono::steady_clock::time_point now,
    std::chrono::steady_clock::duration retention) const {
  if (prompt_tokens.size() <= 1 || buckets_.empty()) {
    return std::nullopt;
  }
  const std::size_t max_tokens = prompt_tokens.size() - 1;
  const std::size_t num_blocks = max_tokens / kPrefixBlockTokens;

  const base::Xxh3Digest domain_digest = ComputePrefixDomainDigest(domain);
  const std::vector<base::Xxh3Digest> block_digests =
      ComputePrefixBlockChain(domain, prompt_tokens);

  std::size_t bucket_probes = 0;
  for (std::size_t step = 0; step <= num_blocks; ++step) {
    const std::size_t b = num_blocks - step;
    const base::Xxh3Digest& probe_key = (b == 0) ? domain_digest : block_digests[b - 1];
    ++bucket_probes;
    const auto it = buckets_.find(probe_key);
    if (it == buckets_.end()) {
      continue;
    }
    const PrefixEntry* best_entry = nullptr;
    for (const auto& entry : it->second) {
      if (entry.key.domain_digest != domain_digest || entry.key.token_count > max_tokens ||
          entry.created > now || now - entry.last_used >= retention) {
        continue;
      }
      if (entry.key.tail_count == 0) {
        if (b > 0 && entry.key.block_index == b - 1 &&
            entry.key.endpoint_digest == block_digests[b - 1]) {
          if (best_entry == nullptr || entry.key.token_count > best_entry->key.token_count) {
            best_entry = &entry;
          }
        }
      } else if (entry.key.block_index == b) {
        const std::size_t tail_count = entry.key.tail_count;
        if ((b * kPrefixBlockTokens) + tail_count <= prompt_tokens.size()) {
          const auto prompt_tail = prompt_tokens.subspan(b * kPrefixBlockTokens, tail_count);
          if (std::equal(prompt_tail.begin(), prompt_tail.end(), entry.key.tail_tokens.begin())) {
            const auto prompt_tail_cond =
                ComputeConditioningDigest(domain.conditioning, b * kPrefixBlockTokens, tail_count);
            if (prompt_tail_cond == entry.key.tail_conditioning_digest) {
              if (best_entry == nullptr || entry.key.token_count > best_entry->key.token_count) {
                best_entry = &entry;
              }
            }
          }
        }
      }
    }
    if (best_entry != nullptr) {
      return PrefixLookupHit{
          .key = best_entry->key,
          .handle = best_entry->handle,
          .reuses = best_entry->reuses,
          .bucket_probes = bucket_probes,
      };
    }
  }
  return std::nullopt;
}

std::optional<std::uint64_t> PrefixBucketTable::FindExact(
    const PrefixEndpointKey& key, std::chrono::steady_clock::time_point now,
    std::chrono::steady_clock::duration retention) const {
  if (key.token_count == 0 || buckets_.empty()) {
    return std::nullopt;
  }
  const base::Xxh3Digest& bucket_digest =
      (key.tail_count == 0) ? key.endpoint_digest : key.parent_digest;
  const auto it = buckets_.find(bucket_digest);
  if (it == buckets_.end()) {
    return std::nullopt;
  }
  for (const auto& entry : it->second) {
    if (entry.key == key && entry.created <= now && now - entry.last_used < retention) {
      return entry.handle;
    }
  }
  return std::nullopt;
}

std::size_t PrefixBucketTable::Size() const noexcept {
  std::size_t count = 0;
  for (const auto& [_, entries] : buckets_) {
    count += entries.size();
  }
  return count;
}

void PrefixBucketTable::Clear() noexcept { buckets_.clear(); }

TransferAcquire SharedPrefixTransfers::Acquire(const base::Xxh3Digest& endpoint_digest) {
  const std::scoped_lock lock(mutex_);
  auto it = in_flight_.find(endpoint_digest);
  if (it == in_flight_.end()) {
    const std::uint64_t id = ++next_ticket_id_;
    in_flight_[endpoint_digest] = id;
    tickets_[id] = TicketState{
        .endpoint_digest = endpoint_digest,
        .waiters = 0,
        .active_followers = 0,
        .completed = false,
        .succeeded = false,
        .source_slot = std::nullopt,
    };
    return TransferAcquire{.ticket_id = id, .is_leader = true};
  }
  const std::uint64_t id = it->second;
  tickets_[id].waiters += 1;
  tickets_[id].active_followers += 1;
  return TransferAcquire{.ticket_id = id, .is_leader = false};
}

bool SharedPrefixTransfers::Complete(std::uint64_t ticket_id, bool succeeded,
                                     std::optional<std::uint32_t> source_slot) {
  const std::scoped_lock lock(mutex_);
  auto it = tickets_.find(ticket_id);
  if (it == tickets_.end() || it->second.completed) {
    return false;
  }
  it->second.completed = true;
  it->second.succeeded = succeeded;
  it->second.failed = !succeeded;
  it->second.source_slot = succeeded ? source_slot : std::nullopt;
  in_flight_.erase(it->second.endpoint_digest);
  if (it->second.waiters == 0 && it->second.active_followers == 0) {
    tickets_.erase(it);
  }
  return true;
}

bool SharedPrefixTransfers::Join(std::uint64_t ticket_id,
                                 std::optional<std::uint32_t>* source_slot_out) {
  const std::scoped_lock lock(mutex_);
  auto it = tickets_.find(ticket_id);
  if (it == tickets_.end() || it->second.waiters == 0) {
    return false;
  }
  if (!it->second.completed && !it->second.failed) {
    --it->second.waiters;
    if (it->second.active_followers > 0) {
      --it->second.active_followers;
    }
    if (source_slot_out != nullptr) {
      *source_slot_out = std::nullopt;
    }
    return false;
  }
  const bool succeeded = it->second.succeeded && !it->second.failed;
  if (source_slot_out != nullptr) {
    *source_slot_out = succeeded ? it->second.source_slot : std::nullopt;
  }
  --it->second.waiters;
  if (!succeeded || source_slot_out == nullptr) {
    if (it->second.active_followers > 0) {
      --it->second.active_followers;
    }
    if (it->second.waiters == 0 && it->second.active_followers == 0) {
      tickets_.erase(it);
    }
  }
  return succeeded;
}

void SharedPrefixTransfers::ReleaseFollower(std::uint64_t ticket_id) noexcept {
  const std::scoped_lock lock(mutex_);
  auto it = tickets_.find(ticket_id);
  if (it == tickets_.end()) {
    return;
  }
  if (it->second.active_followers > 0) {
    --it->second.active_followers;
  }
  if (it->second.waiters == 0 && it->second.active_followers == 0 && it->second.completed) {
    tickets_.erase(it);
  }
}

std::size_t SharedPrefixTransfers::ActiveTransfers() const noexcept {
  const std::scoped_lock lock(mutex_);
  return in_flight_.size();
}

bool SharedPrefixTransfers::HasPendingWaiters() const noexcept {
  const std::scoped_lock lock(mutex_);
  return !in_flight_.empty() || !tickets_.empty();
}

std::size_t SharedPrefixTransfers::WaitersOn(std::uint64_t ticket_id) const noexcept {
  const std::scoped_lock lock(mutex_);
  auto it = tickets_.find(ticket_id);
  if (it == tickets_.end()) {
    return 0;
  }
  return it->second.waiters;
}

std::expected<std::vector<MessagePrefixBoundary>, std::string> DiscoverMessagePrefixBoundaries(
    const PrefixDomain& domain, const chat::Conversation& conversation,
    const chat::ChatTemplate& chat_template, const tokenizer::Tokenizer& tokenizer,
    std::span<const std::int32_t> full_prompt_tokens, const BoundaryEncodeFn& encode,
    const std::function<bool()>* cancelled) {
  if (conversation.messages.empty() || full_prompt_tokens.empty()) {
    return std::vector<MessagePrefixBoundary>{};
  }
  std::vector<MessagePrefixBoundary> boundaries;
  for (std::size_t m = 1; m <= conversation.messages.size(); ++m) {
    if (cancelled != nullptr && *cancelled && (*cancelled)()) {
      break;
    }
    chat::Conversation prefix_conv;
    prefix_conv.messages.assign(conversation.messages.begin(),
                                conversation.messages.begin() + static_cast<std::ptrdiff_t>(m));
    prefix_conv.tools = conversation.tools;
    prefix_conv.add_generation_prompt = false;
    prefix_conv.enable_thinking = conversation.enable_thinking;
    prefix_conv.reasoning_effort = conversation.reasoning_effort;
    prefix_conv.preserve_thinking = conversation.preserve_thinking;
    prefix_conv.template_variables = conversation.template_variables;
    prefix_conv.max_render_bytes = conversation.max_render_bytes;
    prefix_conv.max_live_bytes = conversation.max_live_bytes;
    prefix_conv.max_projection_bytes = conversation.max_projection_bytes;

    auto rendered = chat_template.Render(prefix_conv, {}, cancelled);
    if (!rendered) {
      return std::unexpected(rendered.error().ToString());
    }

    std::vector<tokenizer::TokenId> prefix_tokens;
    if (encode) {
      if (!encode(rendered->text, rendered->specials, prefix_tokens)) {
        break;
      }
    } else if (auto enc =
                   tokenizer.EncodeMarked(rendered->text, rendered->specials, {}, prefix_tokens);
               !enc) {
      return std::unexpected(enc.error().ToString());
    }

    if (!prefix_tokens.empty() && prefix_tokens.size() < full_prompt_tokens.size()) {
      if (CommonPrefix(prefix_tokens, full_prompt_tokens) == prefix_tokens.size()) {
        PrefixEndpointKey key =
            ComputePrefixEndpointKey(domain, full_prompt_tokens, prefix_tokens.size());
        boundaries.push_back(MessagePrefixBoundary{
            .message_count = m,
            .token_count = prefix_tokens.size(),
            .key = key,
        });
      }
    }
  }
  return boundaries;
}

std::expected<ReplyDivergenceBoundary, std::string> DiscoverReplyDivergenceBoundary(
    const chat::Conversation& completed_turn, const chat::ChatTemplate& chat_template,
    const tokenizer::Tokenizer& tokenizer, std::span<const std::int32_t> open_turn_tokens,
    const BoundaryEncodeFn& encode, const std::function<bool()>* cancelled,
    const std::optional<chat::jinja::CivilTime>& now) {
  if (completed_turn.messages.empty()) {
    return ReplyDivergenceBoundary{};
  }
  if (cancelled != nullptr && *cancelled && (*cancelled)()) {
    return std::unexpected("boundary discovery cancelled");
  }

  chat::Conversation conv_a = completed_turn;
  conv_a.continue_assistant = false;
  conv_a.messages.push_back(chat::Message{
      .role = chat::Role::kUser,
      .content = "__llmp_diff_marker_alpha__",
  });

  chat::Conversation conv_b = completed_turn;
  conv_b.continue_assistant = false;
  conv_b.messages.push_back(chat::Message{
      .role = chat::Role::kUser,
      .content = "__llmp_diff_marker_beta__",
  });

  auto rendered_a = chat_template.Render(conv_a, now, cancelled);
  if (!rendered_a) {
    return std::unexpected(rendered_a.error().ToString());
  }
  if (cancelled != nullptr && *cancelled && (*cancelled)()) {
    return std::unexpected("boundary discovery cancelled");
  }
  auto rendered_b = chat_template.Render(conv_b, now, cancelled);
  if (!rendered_b) {
    return std::unexpected(rendered_b.error().ToString());
  }

  std::vector<tokenizer::TokenId> tokens_a;
  std::vector<tokenizer::TokenId> tokens_b;
  if (encode) {
    if (!encode(rendered_a->text, rendered_a->specials, tokens_a) ||
        !encode(rendered_b->text, rendered_b->specials, tokens_b)) {
      return std::unexpected("boundary discovery encode refused");
    }
  } else {
    if (auto enc_a = tokenizer.EncodeMarked(rendered_a->text, rendered_a->specials, {}, tokens_a);
        !enc_a) {
      return std::unexpected(enc_a.error().ToString());
    }
    if (auto enc_b = tokenizer.EncodeMarked(rendered_b->text, rendered_b->specials, {}, tokens_b);
        !enc_b) {
      return std::unexpected(enc_b.error().ToString());
    }
  }

  const std::size_t diff_prefix = CommonPrefix(tokens_a, tokens_b);
  const auto diff_span = std::span(tokens_a).first(diff_prefix);
  const std::size_t stable = CommonPrefix(open_turn_tokens, diff_span);

  return ReplyDivergenceBoundary{
      .open_turn_tokens = open_turn_tokens.size(),
      .next_turn_stable_tokens = stable,
      .diverges_from_open_turn = (stable < open_turn_tokens.size()),
  };
}

}  // namespace llmp::runtime
