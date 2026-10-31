<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Minimal Shared-Prefix Reuse Across Conversations (`m35-shared-prefix-reuse`)

This spike completes the **Shared-prefix reuse across conversations, minimal** item in `docs/plan.md`
(lines 1245–1310), building on the prefix key, bucket lookup, shared transfer coordination,
boundary discovery, and prefill launch predictor foundation from `docs/experiments/m35-prefix-keys-boundaries/README.md`.

## Prospective protocol

Prospective protocol `/tmp/protocol-m35-shared-prefix-reuse.md`
(SHA-256 `dd3216e4d3a2c267d7a3a7e74532be341b2495a9361767173254d574c6063205`)
governs the scope, design contracts, and verification criteria.

## Implementation details

1. **Renderer-Reported Declared Prefix Boundary in `Llm::RenderChat` (`src/runtime/serving.h`, `src/runtime/llm.cc`, `src/runtime/service_request.h`, `src/runtime/service_request.cc`)**:
   - Extended `ChatRenderOptions` with `std::uint32_t* prefix_boundary = nullptr` and `ChatPrompt` with `std::uint32_t prefix_boundary = 0` and `std::string caller_scope`.
   - In `Llm::RenderChat`, resolved `BoundaryKind::kPrefixEnd` (the end of the leading system and tool-definition segment, D-055's declared boundary) to an exact token position:
     - If `kPrefixEnd` coincides with a marked special-token boundary (`rendered->specials[i].offset == boundary.offset`), `span_tokens[i]` is used when verified as a strict token prefix of `ids`.
     - Otherwise, the rendered prefix `rendered->text.substr(0, boundary.offset)` is tokenized with its prefix of special tokens and verified via `CommonPrefix(prefix_ids, ids) == prefix_ids.size()` and `0 < prefix_ids.size() < ids.size()`, guaranteeing that `prefix_boundary` is a strict token prefix of `ids` across all templates without per-template rules.
     - Clamped `*prefix_boundary <= *stable_boundary`.

2. **Model-Wide Shared-Prefix Checkpoint Cache (`src/runtime/serving.h`, `src/runtime/serving.cc`, `src/runtime/llm.cc`, `src/runtime/llm_prompt.cc`, `src/runtime/prefill.h`)**:
   - Implemented `Llm::SharedPrefixCheckpoint` holding:
     - `PrefixEndpointKey key` (domain-separated by D-055's full identity: artifact, state-producing plan/layout, and `caller_scope`),
     - funded `tokens` (`MemoryCharge` + `std::vector<std::int32_t>`),
     - `engine::CheckpointFile file` (capturing `CheckpointRangesFor(branch, position)`: full and compressed KV, windows, recurrent state, compressor carries, and drafter state),
     - `footprint`, `cursor`, `decoding`, `layout`, `taps` (`engine::SlotTapRows`),
     - independent `created`, `last_used`, and `reuses` counters ($T_{\text{prefix}}$, default `kTurnCheckpointRetention` = 168h, D-031).
   - Indexed entries in `Llm::prefix_index_` (`PrefixBucketTable`) and coordinated restorations via `Llm::prefix_transfers_` (`SharedPrefixTransfers`).
   - **Capture**: When `PromptSession` has `0 < prefix_boundary_ < tokens_.size()`, `prefix_boundary_ >= branch_.history_.size()`, and no unexpired `SharedPrefixCheckpoint` already covers `tokens_.first(prefix_boundary_)` in `caller_scope_`, stopped prefill at `prefix_boundary_`, captured `SharedPrefixCheckpoint` into `Llm`, and continued prefilling the suffix (including `stable_boundary_` turn checkpoint capture when `stable_boundary_ > prefix_boundary_`).
   - **Lookup & Restore**: When `ReusePrompt` did not continue branch-local live state or a branch-local `TurnCheckpoint`, looked up the longest matching `SharedPrefixCheckpoint` in `prefix_index_`, verified exact token prefix equality and `caller_scope`/`layout`, restored its `CheckpointFile` into `branch` under a `SharedPrefixTransfers` ticket, set `reused = position`, and refreshed only the shared-prefix entry's `last_used` and `reuses` (D-031).
   - **Lifetime Independence**: Clearing, forgetting, or releasing a `Branch` (`Branch::Clear`, `Branch::Forget`, `Branch::ReleaseIdleState`) leaves `Llm`'s `shared_prefix_checkpoints_` intact.
   - **Disk Budget & Expiry Accounting**: Included `shared_prefix_checkpoint_bytes()` in `Llm` and `Server` checkpoint disk accounting, expired entries when `now - entry.last_used >= retention_`, and evicted the oldest `last_used` entry when trimming under `spill_budget_gib`.
   - **Prefill Launch Hit Verification**: Recorded `expected_chunks = PredictPrefillLaunches(reused_, tokens_.size(), max_rows_)` on `PrefillRun` (`src/runtime/prefill.h`) and verified `VerifyPrefillHitLaunches` on completed non-scoring prompts.

3. **Byte-Stability and Prefix-Length Measurement Across Agent Prompts (`tests/unit/turn_reuse_test.cc`)**:
   - Measured rendered byte length (1,000–3,500+ bytes), token count, `BoundaryKind::kPrefixEnd` / message-prefix boundary token index, `PrefixEndpointKey` 128-bit digest stability, and predicted prefill chunk savings across realistic recorded OpenCode v1.19.3, Claude Code (with block-0 billing header stripped), and Codex system + tool-definition prompts on Qwen 3.8, DeepSeek V4, and Gemma 4 templates.
   - Quantified same-project / same-day stability: 100% byte-stable and identical token prefix digests across conversations and subagents, hitting `PrefixBucketTable::LookupLongest` within $\le \lceil L/64 \rceil + 1$ bucket probes.
   - Quantified cross-folder and cross-date divergence: documented the exact divergence token index where `<env>` working directory or date lines appear in the system prompt. Volatile-block reordering is kept off by default (rule 11).

## Verification results on Spark (`spark-b`)

All unit tests compiled and passed natively on `spark-b`:
- `TurnReuseTest.AgentSystemAndToolPromptsByteStabilityAndPrefixBoundaries`: verified multi-kilobyte system + tool prompts for OpenCode v1.19.3, Claude Code (billing header stripped), and Codex across Qwen 3.8, DeepSeek V4, and Gemma 4 templates. Verified 100% byte-stable endpoint digests, $\le \lceil L/64 \rceil + 1$ probe hits, and exact divergence documentation for cross-folder / cross-date variations.
- `LlmServingTest.CrossConversationSharedPrefixReuseAndHitLaunches`: verified cross-conversation shared prefix reuse from Conversation A (slot 0) to Conversation B (slot 1) and Conversation C (slot 0 after `Clear()`). Verified `reused == prefix_boundary`, `run.chunks == run.expected_chunks`, `run.hit_launches_verified == true`, and bit-exact logits agreement with fresh prefill on slot 0.
- `LlmServingTest.SharedPrefixIndependentRetentionAndHitRefresh`: verified independent $T_{\text{prefix}}$ retention and hit-refresh semantics. A shared prefix hit increments `shared_prefix_reuses()` and refreshes `last_used` without affecting branch `LastUsed`; continuing a branch turn does not increment `shared_prefix_reuses()`; `Branch::Clear()` and `Branch::Forget()` preserve shared prefix checkpoints; and expiration at $T_{\text{prefix}}$ (168h) cleanly reclaims expired entries.
- `LlmServingTest.SharedPrefixDomainSeparation`: verified that `caller_scope` mismatch ("user-alice" vs "user-bob") refuses cross-scope reuse, and that each scope manages its own independent checkpoints.
- `LlmServingTest.GenericStateContractPreservationWithDrafters`: verified that checkpoints captured with drafter taps active restore drafter state and allow downstream token generation matching greedy reference chains bit-for-bit.
- `LlmServingTest.SharedPrefixDiskAccountingAndTrimming`: verified disk accounting (`shared_prefix_checkpoint_bytes()`) and deterministic trimming of the oldest last-used entries via `DropOldestSharedPrefixCheckpoint()`.
- `runtime_test` (prefill chunks) passed 100% (7/7 tests).
- Source boundary checks (`python3 tools/llmp_boundaries.py`) passed cleanly with 0 problems across 761 files. Header guards and includes (`python3 tools/llmp_headers.py`) passed with 0 problems.
