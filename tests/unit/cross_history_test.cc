// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "execution/cross_history.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

namespace {

namespace ex = llmp::execution;

TEST(CrossHistoryRing, MatchesOtherConversationAndExcludesSelf) {
  ex::CrossHistoryRing ring(1024);
  EXPECT_EQ(ring.capacity(), 1024U);
  EXPECT_EQ(ring.live_tokens(), 0U);
  EXPECT_EQ(ex::CrossHistoryRing::BytesFor(ex::CrossHistoryRing::kDefaultCapacity),
            std::uint64_t{44} << 20U);

  const std::vector<std::int32_t> conv1 = {10, 11, 12, 13, 14, 15, 20, 21, 22};
  ring.AppendSegment(/*conv_id=*/100, conv1);
  EXPECT_EQ(ring.live_tokens(), conv1.size());
  EXPECT_GE(ring.BytesUsed(), ex::CrossHistoryRing::BytesFor(1024));

  const std::vector<std::int32_t> query = {10, 11, 12, 13, 14, 15};

  // Own conversation is strictly excluded.
  const auto self_hit = ring.ProposeMatch(/*exclude_conv_id=*/100, query, 4);
  EXPECT_TRUE(self_hit.proposals.empty());
  EXPECT_EQ(self_hit.match_len, 0U);

  // Another conversation matches and receives ProposalSource::kCrossHistory.
  const auto cross_hit = ring.ProposeMatch(/*exclude_conv_id=*/200, query, 4);
  EXPECT_FALSE(cross_hit.ambiguous);
  EXPECT_EQ(cross_hit.match_len, 6U);
  EXPECT_EQ(cross_hit.agreeing, 1U);
  ASSERT_EQ(cross_hit.proposals.size(), 3U);
  EXPECT_EQ(cross_hit.proposals[0].token, 20);
  EXPECT_EQ(cross_hit.proposals[1].token, 21);
  EXPECT_EQ(cross_hit.proposals[2].token, 22);
  for (const auto& p : cross_hit.proposals) {
    EXPECT_EQ(p.source, ex::ProposalSource::kCrossHistory);
    EXPECT_FLOAT_EQ(p.confidence, 1.0F);
  }
}

TEST(CrossHistoryRing, WraparoundSelfExpiresOldTokensAndMatchesAcrossPhysicalWrap) {
  ex::CrossHistoryRing ring(64);
  ASSERT_EQ(ring.capacity(), 64U);

  // Write an early segment that will be overwritten once >64 tokens are appended.
  const std::vector<std::int32_t> early = {1, 2, 3, 4, 5, 6, 90, 91, 92};
  ring.AppendSegment(1, early);

  const std::vector<std::int32_t> early_query = {1, 2, 3, 4, 5, 6};
  ASSERT_EQ(ring.ProposeMatch(2, early_query, 3).proposals.size(), 3U);

  // Push filler tokens so the ring wraps around past capacity 64, and write a
  // segment that straddles the physical index 63 -> 0 boundary.
  std::vector<std::int32_t> filler(52);
  for (std::size_t i = 0; i < filler.size(); ++i) {
    filler[i] = 1000 + static_cast<std::int32_t>(i);
  }
  ring.AppendSegment(3, filler);

  // This segment crosses the physical wrap boundary of the 64-slot ring.
  const std::vector<std::int32_t> straddle = {50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 77, 78};
  ring.AppendSegment(4, straddle);

  EXPECT_EQ(ring.live_tokens(), 64U);

  // Early segment must be expired (never returned or dereferenced).
  const auto expired = ring.ProposeMatch(2, early_query, 3);
  EXPECT_TRUE(expired.proposals.empty());
  EXPECT_EQ(expired.match_len, 0U);

  // Straddling segment must match cleanly across the physical wrap boundary.
  const std::vector<std::int32_t> straddle_query = {50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60};
  const auto wrapped = ring.ProposeMatch(2, straddle_query, 4);
  EXPECT_FALSE(wrapped.ambiguous);
  EXPECT_EQ(wrapped.match_len, 11U);
  ASSERT_EQ(wrapped.proposals.size(), 2U);
  EXPECT_EQ(wrapped.proposals[0].token, 77);
  EXPECT_EQ(wrapped.proposals[1].token, 78);
}

TEST(CrossHistoryRing, SegmentAndMediaSentinelsStopContinuationsAndMatching) {
  constexpr std::int32_t kImagePad = 8888;
  const std::array<std::int32_t, 1> excluded = {kImagePad};

  ex::CrossHistoryRing ring(1024);
  // Two consecutive segments: continuation from seg1 must never bleed into seg2.
  ring.AppendSegment(1, std::vector<std::int32_t>{10, 11, 12, 13, 20});
  ring.AppendSegment(2, std::vector<std::int32_t>{30, 31, 32, 33, 40});

  const auto seg1_hit = ring.ProposeMatch(99, std::vector<std::int32_t>{10, 11, 12, 13}, 5);
  ASSERT_EQ(seg1_hit.proposals.size(), 1U);
  EXPECT_EQ(seg1_hit.proposals[0].token, 20);

  // Media placeholder excluded on ingest stops continuation and blocks cross-media match.
  ring.AppendSegment(3, std::vector<std::int32_t>{50, 51, 52, 53, 60, kImagePad, 61, 62}, excluded);
  const auto media_hit = ring.ProposeMatch(99, std::vector<std::int32_t>{50, 51, 52, 53}, 4);
  ASSERT_EQ(media_hit.proposals.size(), 1U);
  EXPECT_EQ(media_hit.proposals[0].token, 60);

  // Negative sentinel inside a segment acts as a boundary.
  ring.AppendSegment(4, std::vector<std::int32_t>{70, 71, -1, 72, 73, 74, 75, 80});
  const auto across_neg = ring.ProposeMatch(99, std::vector<std::int32_t>{70, 71, -1, 72, 73}, 2);
  EXPECT_TRUE(across_neg.proposals.empty());
  const auto after_neg = ring.ProposeMatch(99, std::vector<std::int32_t>{72, 73, 74, 75}, 2);
  ASSERT_EQ(after_neg.proposals.size(), 1U);
  EXPECT_EQ(after_neg.proposals[0].token, 80);
}

TEST(CrossHistoryRing, SameConvAppendsStitchAcrossBoundaryWhileDifferentConvSeparates) {
  ex::CrossHistoryRing ring(1024);

  // Two consecutive delta appends for the same conv_id stitch seamlessly with
  // no sentinel between them, so n-grams spanning the append boundary match.
  ring.AppendSegment(/*conv_id=*/1, std::vector<std::int32_t>{10, 11, 12});
  ring.AppendSegment(/*conv_id=*/1, std::vector<std::int32_t>{13, 14, 15, 20, 21});
  EXPECT_EQ(ring.live_tokens(), 8U);

  // N-gram [11, 12, 13, 14] straddles the first and second append of conv 1.
  const auto cross_boundary =
      ring.ProposeMatch(/*exclude_conv_id=*/99, std::vector<std::int32_t>{11, 12, 13, 14}, 4);
  EXPECT_FALSE(cross_boundary.ambiguous);
  EXPECT_EQ(cross_boundary.match_len, 4U);
  ASSERT_EQ(cross_boundary.proposals.size(), 3U);
  EXPECT_EQ(cross_boundary.proposals[0].token, 15);
  EXPECT_EQ(cross_boundary.proposals[1].token, 20);
  EXPECT_EQ(cross_boundary.proposals[2].token, 21);

  // Full 6-token suffix spanning both appends also matches; self is still excluded.
  const auto full_span =
      ring.ProposeMatch(/*exclude_conv_id=*/99, std::vector<std::int32_t>{10, 11, 12, 13, 14, 15},
                        4);
  EXPECT_EQ(full_span.match_len, 6U);
  ASSERT_EQ(full_span.proposals.size(), 2U);
  EXPECT_EQ(full_span.proposals[0].token, 20);
  EXPECT_EQ(full_span.proposals[1].token, 21);
  EXPECT_TRUE(
      ring.ProposeMatch(/*exclude_conv_id=*/1, std::vector<std::int32_t>{11, 12, 13, 14}, 4)
          .proposals.empty());

  // Switching conv_id inserts a boundary sentinel: continuations stop and
  // n-grams cannot bridge from conv 1 into conv 2.
  ring.AppendSegment(/*conv_id=*/2, std::vector<std::int32_t>{30, 31, 32, 33, 40});
  EXPECT_EQ(ring.live_tokens(), 14U);

  const auto after_switch =
      ring.ProposeMatch(/*exclude_conv_id=*/99, std::vector<std::int32_t>{12, 13, 14, 15}, 5);
  ASSERT_EQ(after_switch.proposals.size(), 2U);
  EXPECT_EQ(after_switch.proposals[0].token, 20);
  EXPECT_EQ(after_switch.proposals[1].token, 21);

  const auto bridge_attempt =
      ring.ProposeMatch(/*exclude_conv_id=*/99, std::vector<std::int32_t>{20, 21, 30, 31}, 2);
  EXPECT_TRUE(bridge_attempt.proposals.empty());
}

TEST(CrossHistoryRing, ThirtyTwoTokenBackwardSuffixDisambiguationAcrossConversations) {
  ex::CrossHistoryRing ring(1024);

  // Conv 1 matches only the 8-token tail [201..208] -> continues [901, 902].
  ring.AppendSegment(
      1, std::vector<std::int32_t>{500, 501, 201, 202, 203, 204, 205, 206, 207, 208, 901, 902});
  // Conv 2 matches 20 tokens [101..112, 201..208] -> continues [801, 802].
  ring.AppendSegment(
      2, std::vector<std::int32_t>{101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
                                   112, 201, 202, 203, 204, 205, 206, 207, 208, 801, 802});

  const std::vector<std::int32_t> query = {
      101, 102, 103, 104, 105, 106, 107, 108, 109, 110,
      111, 112, 201, 202, 203, 204, 205, 206, 207, 208,
  };
  const auto match = ring.ProposeMatch(/*exclude_conv_id=*/3, query, 4);
  EXPECT_FALSE(match.ambiguous);
  EXPECT_EQ(match.match_len, 20U);
  EXPECT_EQ(match.agreeing, 1U);
  ASSERT_EQ(match.proposals.size(), 2U);
  EXPECT_EQ(match.proposals[0].token, 801);
  EXPECT_EQ(match.proposals[1].token, 802);

  // If conv 2 is excluded (the caller IS conv 2), falls back to conv 1's 8-token match.
  const auto fallback = ring.ProposeMatch(/*exclude_conv_id=*/2, query, 4);
  EXPECT_FALSE(fallback.ambiguous);
  EXPECT_EQ(fallback.match_len, 8U);
  ASSERT_EQ(fallback.proposals.size(), 2U);
  EXPECT_EQ(fallback.proposals[0].token, 901);
  EXPECT_EQ(fallback.proposals[1].token, 902);

  // Adding a disagreeing 20-token match in conv 4 makes conv 3's query ambiguous at 20.
  ring.AppendSegment(
      4, std::vector<std::int32_t>{101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
                                   112, 201, 202, 203, 204, 205, 206, 207, 208, 777, 778});
  const auto ambig = ring.ProposeMatch(/*exclude_conv_id=*/3, query, 4);
  EXPECT_TRUE(ambig.ambiguous);
  EXPECT_EQ(ambig.match_len, 20U);
  EXPECT_EQ(ambig.agreeing, 0U);
  EXPECT_TRUE(ambig.proposals.empty());
}

TEST(CrossHistoryRing, MinNgramAboveMaxNgramRejectsShortMatchesWithoutProposals) {
  ex::CrossHistoryRing ring(1024);
  // Conv 1 has a 9-token match [201..209] -> [901, 902].
  ring.AppendSegment(
      1, std::vector<std::int32_t>{500, 201, 202, 203, 204, 205, 206, 207, 208, 209, 901, 902});

  const std::vector<std::int32_t> query = {
      100, 201, 202, 203, 204, 205, 206, 207, 208, 209,
  };
  const auto m8 = ring.ProposeMatch(/*exclude_conv_id=*/9, query, 2,
                                    ex::HistoryQueryOptions{.min_ngram = 8});
  EXPECT_EQ(m8.match_len, 9U);
  ASSERT_EQ(m8.proposals.size(), 2U);
  EXPECT_EQ(m8.proposals[0].token, 901);

  const auto m10_reject = ring.ProposeMatch(/*exclude_conv_id=*/9, query, 2,
                                            ex::HistoryQueryOptions{.min_ngram = 10});
  EXPECT_TRUE(m10_reject.proposals.empty());
  EXPECT_EQ(m10_reject.match_len, 0U);
  EXPECT_FALSE(m10_reject.ambiguous);

  // Conv 2 adds a 10-token match [100, 201..209] -> [801, 802].
  ring.AppendSegment(
      2, std::vector<std::int32_t>{100, 201, 202, 203, 204, 205, 206, 207, 208, 209, 801, 802});
  const auto m10_accept = ring.ProposeMatch(/*exclude_conv_id=*/9, query, 2,
                                            ex::HistoryQueryOptions{.min_ngram = 10});
  EXPECT_EQ(m10_accept.match_len, 10U);
  ASSERT_EQ(m10_accept.proposals.size(), 2U);
  EXPECT_EQ(m10_accept.proposals[0].token, 801);
  EXPECT_EQ(m10_accept.proposals[1].token, 802);
}

TEST(CrossHistoryRing, EvictOldestAndClearExpireEntriesInO1) {
  ex::CrossHistoryRing ring(1024);
  ring.AppendSegment(1, std::vector<std::int32_t>{10, 11, 12, 13, 20, 21});
  ring.AppendSegment(2, std::vector<std::int32_t>{30, 31, 32, 33, 40, 41});

  const std::vector<std::int32_t> q1 = {10, 11, 12, 13};
  const std::vector<std::int32_t> q2 = {30, 31, 32, 33};
  ASSERT_EQ(ring.ProposeMatch(9, q1, 2).proposals.size(), 2U);
  ASSERT_EQ(ring.ProposeMatch(9, q2, 2).proposals.size(), 2U);

  // Evict the first segment (6 tokens + 1 boundary sentinel = 7).
  ring.EvictOldest(7);
  EXPECT_TRUE(ring.ProposeMatch(9, q1, 2).proposals.empty());
  ASSERT_EQ(ring.ProposeMatch(9, q2, 2).proposals.size(), 2U);

  ring.Clear();
  EXPECT_EQ(ring.live_tokens(), 0U);
  EXPECT_TRUE(ring.ProposeMatch(9, q2, 2).proposals.empty());
}

TEST(CrossHistoryPool, PrincipalIsolationCrossModelSharingAndLruBudget) {
  constexpr std::size_t kCap = 256;
  const std::uint64_t one_ring = ex::CrossHistoryRing::BytesFor(kCap);

  // Budget fits exactly 2 rings.
  ex::CrossHistoryPool pool(ex::CrossHistoryPoolConfig{
      .max_total_bytes = 2 * one_ring,
      .ring_capacity = kCap,
  });

  const ex::CrossHistoryKey alice_tok1{"alice", "tok-sha-1"};
  const ex::CrossHistoryKey bob_tok1{"bob", "tok-sha-1"};
  const ex::CrossHistoryKey alice_tok2{"alice", "tok-sha-2"};

  // Model A and Model B under alice sharing tok-sha-1 share one ring.
  pool.AppendSegment(alice_tok1, /*conv_id=*/1,
                     std::vector<std::int32_t>{10, 11, 12, 13, 14, 99, 100});
  EXPECT_EQ(pool.RingCount(), 1U);
  EXPECT_EQ(pool.TotalBytes(), one_ring);

  const std::vector<std::int32_t> q_alice = {10, 11, 12, 13, 14};
  const auto shared_hit = pool.ProposeMatch(alice_tok1, /*exclude_conv_id=*/2, q_alice, 2);
  ASSERT_EQ(shared_hit.proposals.size(), 2U);
  EXPECT_EQ(shared_hit.proposals[0].token, 99);

  // Principal isolation: bob with the exact same tokenizer never sees alice's data.
  EXPECT_TRUE(pool.ProposeMatch(bob_tok1, /*exclude_conv_id=*/2, q_alice, 2).proposals.empty());

  pool.AppendSegment(bob_tok1, /*conv_id=*/10,
                     std::vector<std::int32_t>{20, 21, 22, 23, 24, 88, 89});
  EXPECT_EQ(pool.RingCount(), 2U);
  EXPECT_EQ(pool.TotalBytes(), 2 * one_ring);

  // Touch alice_tok1 so bob_tok1 becomes the LRU victim.
  ASSERT_NE(pool.Find(alice_tok1), nullptr);

  // Inserting alice_tok2 must evict bob_tok1 (LRU) to stay within budget.
  pool.AppendSegment(alice_tok2, /*conv_id=*/3,
                     std::vector<std::int32_t>{30, 31, 32, 33, 34, 77, 78});
  EXPECT_EQ(pool.RingCount(), 2U);
  EXPECT_LE(pool.TotalBytes(), 2 * one_ring);
  EXPECT_EQ(pool.Find(bob_tok1), nullptr);
  EXPECT_NE(pool.Find(alice_tok1), nullptr);
  EXPECT_NE(pool.Find(alice_tok2), nullptr);

  // ClearPrincipal removes all of alice's rings.
  EXPECT_EQ(pool.ClearPrincipal("alice"), 2U);
  EXPECT_EQ(pool.RingCount(), 0U);
  EXPECT_EQ(pool.TotalBytes(), 0U);

  // EvictOne on empty pool returns false; works when populated.
  EXPECT_FALSE(pool.EvictOne());
  pool.AppendSegment(bob_tok1, 1, std::vector<std::int32_t>{1, 2, 3, 4, 5});
  EXPECT_TRUE(pool.EvictOne());
  EXPECT_EQ(pool.RingCount(), 0U);

  // ClearAll empties the pool.
  pool.AppendSegment(alice_tok1, 1, std::vector<std::int32_t>{1, 2, 3, 4, 5});
  pool.AppendSegment(bob_tok1, 2, std::vector<std::int32_t>{6, 7, 8, 9, 10});
  pool.ClearAll();
  EXPECT_EQ(pool.RingCount(), 0U);
  EXPECT_EQ(pool.TotalBytes(), 0U);

  // Pool whose budget is smaller than one ring returns nullptr without allocating.
  ex::CrossHistoryPool tiny(ex::CrossHistoryPoolConfig{
      .max_total_bytes = one_ring - 1,
      .ring_capacity = kCap,
  });
  EXPECT_EQ(tiny.GetOrCreate(alice_tok1), nullptr);
  EXPECT_EQ(tiny.RingCount(), 0U);
  EXPECT_EQ(tiny.TotalBytes(), 0U);
}

TEST(CrossHistoryRing, ConcurrentReadersAndWriterStayConsistent) {
  ex::CrossHistoryRing ring(1024);
  ring.AppendSegment(1, std::vector<std::int32_t>{10, 11, 12, 13, 14, 15, 42, 43});

  std::atomic<bool> stop{false};
  std::thread writer([&] {
    for (std::uint64_t iter = 0; iter < 200; ++iter) {
      ring.AppendSegment(100 + iter, std::vector<std::int32_t>{10, 11, 12, 13, 14, 15, 42, 43});
    }
    stop.store(true, std::memory_order_release);
  });

  std::vector<std::thread> readers;
  for (int r = 0; r < 4; ++r) {
    readers.emplace_back([&] {
      const std::vector<std::int32_t> q = {10, 11, 12, 13, 14, 15};
      while (!stop.load(std::memory_order_acquire)) {
        const auto m = ring.ProposeMatch(999999, q, 2);
        if (!m.proposals.empty()) {
          EXPECT_EQ(m.proposals[0].token, 42);
        }
      }
    });
  }

  writer.join();
  for (auto& t : readers) t.join();
}

TEST(CrossHistoryRing, TimeBudgetThrottlesEffectiveScanLimitAndRecovers) {
  ex::CrossHistoryRing ring(1024, /*target_lookup_us=*/50.0);
  EXPECT_EQ(ring.effective_scan_limit(), ex::CrossHistoryRing::kScanLimit);

  // Slow lookups (> 50 µs) throttle effective_scan_limit down toward kMinScanLimit.
  for (int i = 0; i < 32; ++i) {
    ring.ObserveLookup(120.0, false);
  }
  EXPECT_LT(ring.effective_scan_limit(), ex::CrossHistoryRing::kScanLimit);
  EXPECT_GE(ring.effective_scan_limit(), ex::CrossHistoryRing::kMinScanLimit);
  const std::size_t throttled = ring.effective_scan_limit();

  // Fast lookups (< 25 µs) allow effective_scan_limit to recover back upward.
  for (int i = 0; i < 64; ++i) {
    ring.ObserveLookup(5.0, true);
  }
  EXPECT_GT(ring.effective_scan_limit(), throttled);
  EXPECT_GT(ring.hit_rate_ema(), 0.5);
}

TEST(CrossHistoryPool, OpportunisticGrowOnWrapAndShrinkOrEvictUnderPressure) {
  constexpr std::size_t kInitCap = 64;
  constexpr std::size_t kMaxCap = 256;
  const std::uint64_t cap256_bytes = ex::CrossHistoryRing::BytesFor(kMaxCap);
  ex::CrossHistoryPool pool(ex::CrossHistoryPoolConfig{
      .max_total_bytes = cap256_bytes * 2U,
      .ring_capacity = kInitCap,
      .max_ring_capacity = kMaxCap,
      .target_lookup_us = 50.0,
  });

  const ex::CrossHistoryKey key{"alice", "tok-grow"};
  auto ring = pool.GetOrCreate(key);
  ASSERT_NE(ring, nullptr);
  EXPECT_EQ(ring->capacity(), kInitCap);

  // Feed positive fast lookup observations so hit_rate_ema > 0.02 and lookup_ema_us <= 37.5 µs.
  for (int i = 0; i < 12; ++i) {
    ring->ObserveLookup(5.0, true);
  }
  // Append enough tokens to wrap the 64-token ring and trigger opportunistic growth to 128.
  std::vector<std::int32_t> seg(70);
  for (std::size_t i = 0; i < seg.size(); ++i) seg[i] = static_cast<std::int32_t>(100 + i);
  pool.AppendSegment(key, /*conv_id=*/1U, seg);
  EXPECT_EQ(ring->capacity(), 128U);
  EXPECT_EQ(pool.TotalBytes(), ex::CrossHistoryRing::BytesFor(128U));

  // Verify live tokens survived re-indexing after growth.
  const std::vector<std::int32_t> query{160, 161, 162, 163, 164, 165};
  const auto match = pool.ProposeMatch(key, /*exclude_conv_id=*/2U, query, 4);
  ASSERT_FALSE(match.proposals.empty());
  EXPECT_EQ(match.proposals[0].token, 166);

  // ShrinkOrEvictTo shrinks the oversized ring back to ring_capacity (64) without evicting it.
  const std::uint64_t cap64_bytes = ex::CrossHistoryRing::BytesFor(kInitCap);
  const std::uint64_t freed_shrink = pool.ShrinkOrEvictTo(cap64_bytes);
  EXPECT_GT(freed_shrink, 0U);
  EXPECT_EQ(pool.RingCount(), 1U);
  EXPECT_EQ(ring->capacity(), kInitCap);
  EXPECT_EQ(pool.TotalBytes(), cap64_bytes);

  // Under severe host memory pressure (< 256 MiB free), TrimToAvailableHostBytes evicts all rings.
  const std::uint64_t freed_evict = pool.TrimToAvailableHostBytes(std::uint64_t{128} << 20U);
  EXPECT_EQ(freed_evict, cap64_bytes);
  EXPECT_EQ(pool.RingCount(), 0U);
  EXPECT_EQ(pool.TotalBytes(), 0U);
}

TEST(CrossHistoryPool, ConfigForHostBytesScalesOpportunistically) {
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30U;
  constexpr std::uint64_t kMiB = std::uint64_t{1} << 20U;

  // 128 GiB Spark with 64 GiB available: capped at 4 GiB, 1M initial ring capacity.
  const auto spark = ex::CrossHistoryPool::ConfigForHostBytes(128 * kGiB, 64 * kGiB);
  EXPECT_EQ(spark.max_total_bytes, 4 * kGiB);
  EXPECT_EQ(spark.ring_capacity, std::size_t{1} << 20U);
  EXPECT_GE(spark.max_ring_capacity, std::size_t{1} << 24U);

  // 64 GiB workstation with 16 GiB available: 16/8 = 2 GiB (<= 1/8 available).
  const auto ws = ex::CrossHistoryPool::ConfigForHostBytes(64 * kGiB, 16 * kGiB);
  EXPECT_EQ(ws.max_total_bytes, 2 * kGiB);
  EXPECT_EQ(ws.ring_capacity, std::size_t{1} << 20U);

  // Small 16 GiB host with 128 MiB available: floored at 32 MiB, 256K initial capacity.
  const auto small = ex::CrossHistoryPool::ConfigForHostBytes(16 * kGiB, 128 * kMiB);
  EXPECT_EQ(small.max_total_bytes, 32 * kMiB);
  EXPECT_EQ(small.ring_capacity, std::size_t{1} << 18U);
}

TEST(CrossHistoryPool, ShrinkOrEvictToZeroSkipsShrinkAndEvictsGrownRingDirectly) {
  constexpr std::size_t kInitCap = 64;
  constexpr std::size_t kMaxCap = 256;
  const std::uint64_t cap256_bytes = ex::CrossHistoryRing::BytesFor(kMaxCap);
  ex::CrossHistoryPool pool(ex::CrossHistoryPoolConfig{
      .max_total_bytes = cap256_bytes * 2U,
      .ring_capacity = kInitCap,
      .max_ring_capacity = kMaxCap,
      .target_lookup_us = 50.0,
  });

  const ex::CrossHistoryKey key{"alice", "tok-emergency"};
  auto ring = pool.GetOrCreate(key);
  ASSERT_NE(ring, nullptr);
  ASSERT_EQ(ring->capacity(), kInitCap);

  // Trigger opportunistic growth from 64 -> 128.
  for (int i = 0; i < 12; ++i) {
    ring->ObserveLookup(5.0, true);
  }
  std::vector<std::int32_t> seg(70);
  for (std::size_t i = 0; i < seg.size(); ++i) seg[i] = static_cast<std::int32_t>(100 + i);
  pool.AppendSegment(key, /*conv_id=*/1U, seg);
  ASSERT_EQ(ring->capacity(), 128U);
  const std::uint64_t cap128_bytes = ex::CrossHistoryRing::BytesFor(128U);
  ASSERT_EQ(pool.TotalBytes(), cap128_bytes);

  // Emergency eviction to target_bytes == 0 (< base_ring_bytes) must skip Pass 1
  // (no ShrinkCapacity rebuild at base capacity) and evict directly in Pass 2.
  const std::uint64_t freed = pool.ShrinkOrEvictTo(0U);
  EXPECT_EQ(freed, cap128_bytes);
  EXPECT_EQ(pool.RingCount(), 0U);
  EXPECT_EQ(pool.TotalBytes(), 0U);
  // Our external handle proves ShrinkCapacity was never called on the grown ring.
  EXPECT_EQ(ring->capacity(), 128U);
}

TEST(CrossHistoryPool, TrimToAvailableHostBytesEnforcesCeilingUntilRecovery) {
  constexpr std::uint64_t kMiB = std::uint64_t{1} << 20U;
  constexpr std::size_t kCap = 256;
  const std::uint64_t one_ring = ex::CrossHistoryRing::BytesFor(kCap);

  ex::CrossHistoryPool pool(ex::CrossHistoryPoolConfig{
      .max_total_bytes = 2 * one_ring,
      .ring_capacity = kCap,
  });

  const ex::CrossHistoryKey key{"alice", "tok-pressure"};
  const std::vector<std::int32_t> tokens = {10, 11, 12, 13, 14, 15, 20, 21};
  pool.AppendSegment(key, /*conv_id=*/1U, tokens);
  ASSERT_EQ(pool.RingCount(), 1U);
  ASSERT_EQ(pool.TotalBytes(), one_ring);

  // Low available host RAM (20 MiB < 256 MiB) trims pool to 0 and holds
  // effective_max_total_bytes_ at 0 until memory recovers.
  const std::uint64_t freed = pool.TrimToAvailableHostBytes(20 * kMiB);
  EXPECT_EQ(freed, one_ring);
  EXPECT_EQ(pool.RingCount(), 0U);
  EXPECT_EQ(pool.TotalBytes(), 0U);

  // Subsequent AppendSegment must allocate 0 bytes while under pressure.
  pool.AppendSegment(key, /*conv_id=*/2U, tokens);
  EXPECT_EQ(pool.RingCount(), 0U);
  EXPECT_EQ(pool.TotalBytes(), 0U);
  EXPECT_EQ(pool.Find(key), nullptr);

  // Once available host RAM recovers (>= 256 MiB), normal allocation resumes.
  EXPECT_EQ(pool.TrimToAvailableHostBytes(256 * kMiB), 0U);
  pool.AppendSegment(key, /*conv_id=*/3U, tokens);
  EXPECT_EQ(pool.RingCount(), 1U);
  EXPECT_EQ(pool.TotalBytes(), one_ring);
  EXPECT_NE(pool.Find(key), nullptr);
}

}  // namespace
