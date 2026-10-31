<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Prefix Keys, Message-Prefix & Differential Reply Boundary Discovery, and Prefill Hit Verification

This spike implements the shared prefix key and boundary infrastructure from `docs/plan.md`
("Shared prefix cache, generic over state contracts, if prompts share prefixes", lines 1266–1305),
`docs/flare-assessment.md` §4 & §11, and `docs/locals-assessment.md` §3.

## Prospective protocol

Prospective protocol `/tmp/protocol-m35-prefix-keys-boundaries.md`
(SHA-256 `167152658f9459fdc0dd38568147cde24a812a98d90957fc358293b5092eb723`)
governs the scope, design contracts, and verification criteria.

## Implementation details

1. **Chained 128-Bit XXH3 Prefix Keys over 64-Token Blocks (`src/runtime/prefix_key.h`, `src/runtime/prefix_key.cc`, `src/runtime/CMakeLists.txt`)**:
   - `PrefixDomain` encapsulates D-055's full prefix identity: `artifact_id`, `plan_id`, `caller_scope`, and positional `ConditioningInput` entries (e.g. image/media content digests), domain-separated from model identity alone.
   - `ComputePrefixDomainDigest` hashes `"llmp.prefix.domain.v1"` and length-prefixed `artifact_id`, `plan_id`, and `caller_scope` via `base::Xxh3`.
   - `ComputePrefixBlockChain` computes 128-bit XXH3 hashes chained over fixed 64-token blocks (`kPrefixBlockTokens = 64`), independent of state-contract block grain. Each block $b$ hashes `parent_digest`, `b`, the 64 token IDs, and canonical sorted `ConditioningInput` entries located in $[64b, 64(b+1))$.
   - `PrefixEndpointKey` and `ComputePrefixEndpointKey` key endpoints exactly: full-block endpoints carry `tail_count = 0` with `endpoint_digest = block_digests[b]`; mid-block endpoints carry `tail_count = r` ($1 \le r < 64$), `tail_tokens[0..r)`, `tail_conditioning_digest`, and `endpoint_digest` hashing `("llmp.prefix.tail.v1", parent_digest, b, tail_count, tail_tokens, tail_conditioning_digest)`.

2. **Per-Block Bucket Lookup, Independent Retention (`T_prefix`), and Shared Transfer Rendezvous (`PrefixBucketTable`, `SharedPrefixTransfers`)**:
   - `PrefixBucketTable`: indexes stored endpoints into per-block buckets keyed by `endpoint_digest` for full blocks and `parent_digest` for mid-block tails, bounding lookup to $\le \lceil \text{prompt\_tokens.size()} / 64 \rceil + 1$ bucket probes (probed highest block down to 0).
   - On a hit, refreshes only the matching prefix entry's `last_used = now` and increments `reuses` under independent retention $T_{\text{prefix}}$ (`kTurnCheckpointRetention` = 168h default, D-031).
   - `SharedPrefixTransfers`: coordinates concurrent waiters restoring the same prefix `endpoint_digest`, designating the first caller as leader (`is_leader = true`) and subsequent callers as followers sharing the same ticket (`is_leader = false`). `Complete` records the outcome, clears the in-flight transfer, and releases waiters.

3. **Renderer-Agnostic Message-Prefix & Differential Reply Boundary Discovery (`DiscoverMessagePrefixBoundaries`, `DiscoverReplyDivergenceBoundary`)**:
   - `DiscoverMessagePrefixBoundaries`: renders message prefixes $m \in \{1 \dots M\}$ with `add_generation_prompt = false` through `chat_template.Render` and `tokenizer.EncodeMarked`, keeping a boundary iff the prefix tokens form a strict token prefix of the full prompt.
   - `DiscoverReplyDivergenceBoundary`: locates where the next turn's rendering of a reply diverges from the open turn by rendering two follow-ups with distinct marker strings (`"__llmp_diff_marker_alpha__"` vs `"__llmp_diff_marker_beta__"`), taking their common token prefix, and determining stable tokens via `CommonPrefix(open_turn_tokens, diff_prefix)` without per-template rules.

4. **Prefill-Launch Predictor Hit Check (`PredictPrefillLaunches`, `VerifyPrefillHitLaunches` in `src/runtime/prefill.h`, `src/runtime/prefill.cc`)**:
   - `PredictPrefillLaunches`: steps `from` to `end` under `PrefillRows(end - at, rows)` matching `RunPrefillChunks` exact tiling rules (including `kPrefillTiledFrom = 1024` and `kPrefillRowTile = 8`).
   - `VerifyPrefillHitLaunches`: compares predicted chunk count for remaining prompt tokens against observed chunk launches.

## Verification results on Spark (`spark`)

All unit and GPU tests compiled and passed natively on `spark` (`spark-c4e2`):
- `TurnReuseTest.PrefixKeysDomainSeparationAndChainedBlocks`: verified domain separation across `artifact_id`, `plan_id`, `caller_scope`, and `ConditioningInput` position/digest, 64-token block chaining, full-block and mid-block endpoint keys, and tail mutation sensitivity.
- `TurnReuseTest.PrefixBucketTableOneProbePerBlockAndIndependentRetention`: verified exact longest matching for both full-block and mid-block endpoints, $\le \lceil L / 64 \rceil + 1$ bucket probes, hit refresh of `reuses` and `last_used`, and independent retention expiry after 168 hours.
- `TurnReuseTest.SharedPrefixTransfersDeduplicatesConcurrentWaiters`: verified leader election, concurrent waiter deduplication, ticket assignment, and clean completion.
- `TurnReuseTest.DiscoverMessagePrefixAndReplyDivergenceBoundaries`: verified renderer-agnostic message prefix boundaries and differential reply divergence discovery across Qwen 3.8 (`RenderQwen38`), DeepSeek V4 (`RenderDeepSeekV4`), and Gemma 4 (`RenderGemma4`).
- `TurnReuseTest.PredictAndVerifyPrefillHitLaunchesMatchesRunPrefillChunks`: verified prefill launch prediction and hit verification against `RunPrefillChunks` across untiled (512), tiled (2048), multi-chunk tiled, prefix-reuse, and complete-reuse geometries.
- `runtime_test`: all test suites including `PrefillChunk.*` passed.
