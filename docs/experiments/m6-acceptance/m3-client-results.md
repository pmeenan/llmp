<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M6 Named-Client A→B→A & Context-Compacted Release Results (M3)

Executed on `spark-b` (GB10, `--gpu-functional --mem 24G`) on 2026-12-20
against `Qwen2.5-0.5B` FP16 (`2a061cb5a6460ddf6f65fc36fd2c6abae026944cb84d14de652773dfbb4077ff`)
and EXL3 4.0 (`cc8cd68227f00ab6a633b23f24a27a969b5ef8b1f0909f65f52a70fdf157f04f`)
using [budgets.json](budgets.json):
- `B_half = 4,299,161,600` B (`4,100 MiB`)
- `startup_host_bytes = 1,132,462,080` B (`1,080 MiB`)
- `context = 8,192`, `max_slots = 4`, `spill_budget_gib = 128`, `keep_across_restart = false`

## Bug found and fixed during M3

Initial runs against prebuilt `llmp-runtime` (`520b4b467`) passed every
check under the default `retained_state_gib = 16`, **but** surfaced a real
release bypass under `retained_state_gib = 0` (`J-spill`):

- **Root cause:** when `retained_state_gib = 0` (`retained_cap_ = 0`),
  `ServingRetention::Retire()` discards the entry when `MakeRoom` fails
  (leaving `retention.entries.continuation == 0`), while
  `Server::SpillBranchesToStore` / `Llm::WriteBranchSpill` writes
  `branch.store_entry_` directly onto `spill/entries/` with no `scope`,
  `affinity`, or `RetentionIndex` link.
- **Pre-fix symptom** (jobs `m6-m3-verify`, `m6-m3-diag2` on `520b4b467`):
  - `A1` returned a valid `llmp-continuation` handle (`0e6c6d41...`), `B1`
    spilled A's 96 MiB state to `spill/entries/slab-0.spill`
    (`entry_store.used_bytes = 100,663,296`, `a_state_resident = 0`).
  - Sending `x-claude-code-context-compacted: true` (matching
    `x-claude-code-session-id`) and `POST /llmp/v1/continuations/close`
    with `A1`'s handle left `ended.released == 0` and
    `entry_store.used_bytes == 100,663,296` unchanged; replaying `A1`
    revived the compacted+closed lineage with
    `cache_read_input_tokens = 7,519`.
- **Fix** (minimal branch-level release tracking; preserves D-007 and
  D-050):
  - Exposed `ReleaseLedger::Open` and added `ReleaseLedger::ReleaseKeyOf`
    (forwarded through `ServingRetention::OpenHandle` / `ReleaseKeyOf`).
  - Added `Llm::Branch::BranchRelease{scope, affinity, lineage}` (set in
    `NodeBackend::RetireRetention` when a retaining turn finishes, cleared
    when a turn does not publish or `ReleaseHistory` / `DropStoreEntry`
    runs).
  - Added `Llm::ReleaseBranchSpills` / `Server::ReleaseSpilledBranches`,
    invoked on `x-claude-code-context-compacted` (`Arrived` and direct
    `AdmitRetention`) and `POST /llmp/v1/continuations/close`. Evicted
    matching non-held branches drop their `store_entry_` and clear history
    so compaction/close cannot revive; resident branches drop only the
    release tag and any stale disk copy, never resident memory (D-007).
  - Note: `retention.ended.released` tracks `RetentionIndex` entries only,
    so releasing an unindexed `retained_state_gib = 0` branch spill frees
    `entry_store.used_bytes` and prevents revival without incrementing
    `ended.released`.
- **Unit tests** (job `m6-m3-build` + `m6-m3-verify-patched` on `spark-b`,
  `~/src/llmp-m6-m3`, `-DLLMP_CUDA_ARCHITECTURES=121`):
  - `retention_release_test`: passed
  - `retention_serving_test`: 31/31 passed
  - `entry_spill_test`: 22/22 passed (including new
    `EntrySpillTest.BranchSpillReleaseMatchesAffinityAndLineage`)
  - `python3 tools/llmp_boundaries.py`: `1121 files, 0 problem(s)`

## Live HTTP results (patched `llmp-runtime`, job `m6-m3-verify-patched`)

All **7 / 7** scenario suites passed (exit 0, 25 s).

### 1. A→B→A switching over client protocols

| Scenario | Protocol | Orientation | `M_state` | A1 tokens | A1 `ttft_s` | A1 `llmp-continuation` | B1 A displaced (MiB) | A2 cached / prompt | A2 `ttft_s` | Same handle |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `openai_o1_partial` | `/v1/chat/completions` (SSE) | `o1` (FP16→EXL3→FP16) | 16 GiB | 7,512 | 1.051 | `2bf20bee…` (48 hex) | 146.0 / 1,240.0 | 7,535 / 7,555 | 0.198 | yes |
| `messages_o1_partial_compaction` | `/v1/messages` (SSE) | `o1` (FP16→EXL3→FP16) | 16 GiB | 7,366 | 0.259 | `71d14ca1…` (48 hex) | 146.0 / 1,240.0 | 7,389 / 7,409 | 0.214 | yes |
| `messages_o1_partial_compaction` (non-stream) | `/v1/messages` (JSON) | `o1` | 16 GiB | — | — | `1896e100…` (48 hex) | — | 7,408 / 7,409 | 0.052 total | — |
| `messages_o1_spill_compaction` | `/v1/messages` (SSE) | `o1` (forced spill) | 0 GiB | 7,507 | 1.061 | `1016a800…` (48 hex) | 146.0 / 1,240.0 (`a_state_res=0`) | 7,530 / 7,545 | 0.179 | new (`fa1d525d…`) |
| `messages_o2_partial` | `/v1/messages` (SSE) | `o2` (EXL3→FP16→EXL3) | 16 GiB | 7,361 | 1.983 | `a8342072…` (48 hex) | 146.0 / 584.0 | 7,384 / 7,399 | 0.144 | yes |

On streaming `/v1/messages`, `message_start.message.usage` is emitted
immediately on admission (before prefill determines prefix reuse), so it
reports `cache_read_input_tokens: 0`; `message_delta.usage` reports the
exact post-prefill reuse (`7,389`). This matches
[client-api-baseline.md](../../client-api-baseline.md#L179-L180).

In `messages_o1_spill_compaction`, `spill/entries/slab-0.spill` (1 GiB
preallocated slab) was verified on disk after `B1`, with
`entry_store.used_bytes = 100,663,296` (96 MiB) and
`a.state_resident_bytes = 0`.

### 2. Context-compacted release (`x-claude-code-context-compacted: true`)

| Scenario | Test | `entries.continuation` | `ended.released` | `entry_store.used_bytes` | Replay `cache_read` | Result |
| --- | --- | --- | --- | --- | ---: | --- |
| `messages_o1_partial_compaction` | Cross-session isolation (`sess-other` compacted) | unchanged | delta `0` | unchanged | — | **PASS** |
| `messages_o1_partial_compaction` | Cross-model compaction (`sess-a` compacted on B) | `7 → 5` | `2 → 5` | `1,107,296,256 → 503,316,480` (−576 MiB) | `0` (vs `7,389` pre) | **PASS** |
| `compaction_without_session_id` | Compaction header without `x-claude-code-session-id` | unchanged | delta `0` | unchanged | — | **PASS** (D-148) |
| `messages_o1_spill_compaction` | Cross-model compaction under `M_state = 0` (`J-spill`) | `0 → 0` | `0 → 0` | `201,326,592 → 100,663,296` (−96 MiB) | `0` (vs `7,530` pre) | **PASS** (fixed) |

Note: on the pre-fix `520b4b467` run (`m6-m3-diag2`), cross-session
isolation also passed (`sess-alpha` replay stayed `7,240` after
`sess-beta` compacted), and default `M_state = 16` cross-model compaction
passed (`entries 5 → 4`, `ended.released 0 → 2`,
`entry_store 805,306,368 → 603,979,776`, replay `24` vs `7,240`).

### 3. Explicit close (`POST /llmp/v1/continuations/close`)

| Scenario | Test | HTTP / body | `entries.continuation` | `ended.released` | `entry_store.used_bytes` | Replay cached | Result |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| `explicit_close_oai` | Close active handle (OpenAI) | `200 {"status":"ok"}` | `3 → 1` | `0 → 2` | — | `0` | **PASS** |
| `explicit_close_oai` | Idempotent close (same handle) | `200` | — | — | — | — | **PASS** |
| `explicit_close_oai` | Forged handle (`"0" * 48`) | `200` | — | — | — | — | **PASS** |
| `explicit_close_oai` | Wrong `Content-Type` (`text/plain`) | `415` | — | — | — | — | **PASS** |
| `explicit_close_oai` | Missing `handle` field | `400` | — | — | — | — | **PASS** |
| `messages_o1_spill_close` | Close spilled handle under `M_state = 0` (`J-spill`) | `200` | `0 → 0` | `0 → 0` | `503,316,480 → 402,653,184` (−96 MiB) | `0` | **PASS** (fixed) |

Note: on the pre-fix `520b4b467` run, `explicit_close_messages` also
passed under `M_state = 16` (`HTTP 200`, `entries 4 → 3`,
`ended.released 6 → 7`).
