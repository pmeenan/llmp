<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M6 schedule

Working schedule for [M6](plan.md#m6--first-useful-product-abba-with-partial-retention)
(started 2026-12-15). The plan's scope and exit criteria are the contract; this file
holds lanes, slices, conflict groups and status. Delete it (fold outcomes into the
M6 record) at closeout.

**How a slice runs (owner, 2026-12-15):** a builder (Opus, high effort) in its own
worktree from `main` (Spark copy `~/src/llmp-m6-<slice>`); a heavy-path slice gets one adversarial review (Opus, high)
that fixes what it finds; before commit two cross-family reviews (Codex
`gpt-6.3-astra` medium, Gemini 4 Neon medium) check that it is correct, clean and not
over-complicated; the orchestrator decides on their findings, merges and commits
`[M6] ...`, one squashed commit per slice.

## Owner answers (2026-12-15)

- **Block sharing is generic in M6:** R0's spike measures block-table attention
  against a position-major layout with VMM page aliasing (no kernel indirection);
  the winner lands in the shared state contract and attention components for every
  family (optimize once), not only the acceptance pair.
- **One durable spill format:** retention entries spill in one format; with
  `keep_across_restart` (D-105) they are re-adopted at startup, digest-checked;
  otherwise deleted at startup. Amends retention-policy.md's same-process rule
  (R5 records the decision).
- **Acceptance runs** (D-055, ~1–2 days exclusive) are approved when M6 code is
  done, split across both Sparks.
- **sparkDash:** the orchestrator runs it locally at `df6a223` against a Spark to
  record A3's observation.
- **Spill writes are device-agnostic, not from a drive rating** (owner, 2026-12-15:
  "writes minimized but available when needed"). Replaces "pin the write budget from
  rated endurance" (D-055, retention-policy.md "Bounds and defaults"); R5 records the
  decision. Proposed strategy (orchestrator):
  1. *Write only under pressure:* never spill at publish or idle; state stays resident
     until reclaim needs its bytes, after clean weights and released/expired entries.
  2. *Never write twice:* block-granular, content-identified spill; shared/immutable
     blocks written once; a restored entry keeps its clean disk copy, so re-eviction
     of unchanged blocks writes nothing.
  3. *Value gate:* spill only when measured recompute cost exceeds restore cost by a
     margin; short, cheap-to-recompute state is dropped, never written.
  4. *Token bucket, capacity-proportional:* burst = `S_spill`; sustained refill a small
     fraction of the spill filesystem's size per day (default ~2%/day, i.e. ~0.02 DWPD,
     because SSD endurance scales with capacity); as the bucket drains the value gate
     rises, so only the most expensive state is written; empty → drop with reason
     `write budget`. Config key overrides; 0 disables spill.
  5. *SSD-friendly I/O:* large aligned direct writes into preallocated files, discard
     freed ranges; `llmp_spill_write_bytes_total` exported.
  The measured M6 workload must not hit the bucket at its defaults.
- **GLM-5.3** single-Spark work was a side quest; its performance is accepted, and
  further optimization is M4's.

## Conflict groups

Two slices in one group never build at once.

| Group | Files |
| --- | --- |
| API | `src/runtime/api_connection.cc`, `api_server.*`, `api_stream.cc` |
| CORE | `src/runtime/serving.*`, `serving_swap.cc`, `serving_memory.cc`, `service_backend.*`, `service_cohort.cc` |
| LLM | `src/runtime/llm*.cc`, `src/engine/live_state.*`, attention components |
| CAT | catalog, `memory/reclaim.*`, victims |
| CFG | `node_config.*`, `model_settings.*` |
| PN | `src/engine/paged_node.*` |
| TOOLS | `tools/` only |

## Slices

Status: `queued` · `building` · `review` · `xreview` (cross-family) · `landed <sha>` · `blocked`

| ID | Slice | Depends | Groups | Status |
| --- | --- | --- | --- | --- |
| A1 | `/healthz` + `/readyz` on the chat listener | — | API | landed |
| A2 | Metrics snapshot + Prometheus exposition (new `runtime/metrics.*`) | — | — | landed a7598d40 |
| A3 | `/metrics` route + counter hooks; sparkDash card | A1, A2 | API, CORE(small) | building |
| B1 | Release state machine (lineage handles, close, suppression; host-only) | — | — | landed |
| B2 | Release on the wire (handle header, close route, compaction release; decision entry) | B1 | API | queued |
| B3 | Request classes, streaming max queue wait, progress events (D-042) | — | API, CFG | queued |
| R0 | State-block sharing design + spike → chose per-tensor extent aliasing ([design](state-block-sharing.md)) | — | — | landed |
| R1 | Retention index (entries, identity, lookup, generations, grace, caps, expiry, miss reasons) | — | — | landed cd85caf8 |
| R2 | Retention claims in the catalog; D-050 M6 rows | R1 | CAT | merging |
| R3a | VMM provider: several mappings of one backing, release guard, fake backend, GPU alias test | R0 | providers | xreview |
| R3b | State contract: `ShareableExtents`, `ForkCopies`, byte-exact over every family's layout | R0 | model | landed |
| R3c | Catalog: shared state block charged once, places and holders; invariants (R2 claims attach) | R3a, R2 | CAT | queued |
| R3d | `LiveState`: adopt, publish, copy-on-write guard, `SpillTrack` | R3a–c | LLM | queued |
| R3e | Serving: branch regions decoupled from slots; peer pages / shared-prefix entries become forks; fork cost vs copy | R3d, R4 | LLM, CORE | queued |
| R4 | Entries wired into serving (admission, publish at retirement, usage counts) | R1–R3, P1 | CORE, LLM | queued |
| R5 | Entry spill (block-granular, digest on restore, `S_spill`, write budget, storage scheduling) | R4 | LLM, CORE | queued |
| R6 | Victim order + maintenance sweep, `M_state` caps | R2, R4 | CAT, CORE | queued |
| P1 | Per-model residency records (no behaviour change) | — | CORE | landed |
| P2 | Partial eviction in production (fix cold-arrival regression, drop flag, displacement record) | P1 | CORE | queued |
| P3 | Per-model / disjoint-range workspace backing | — | PN | landed |
| P4 | Concurrent cohorts across resident models; all-resident control | P1, P3 | CORE | queued |
| P5 | Swap pipelining + load order (explore, keep what pays) | P2 | CORE, PN | queued |
| S1 | Switching policies (priority-aware, run-to-completion, time-slicing), keys, per-alias overrides | — | CFG, scheduler | landed |
| S2 | Per-request switch breakdown (queue, paging, first-token compute, pauses, bytes) | S1, P1 | API, CORE | queued |
| S3 | B-while-A measurement under each policy | S2, P2 | — | queued |
| M0a | Acceptance harness skeleton: frozen transcript, hashes, caps, seed, reference arms | — | TOOLS | landed |
| M0b | Budget/displacement measurement (`F`,`J`,`R`,`E`,`S`, `B_all`/`B_half`) | P2, R5 | — | queued |
| M0c | Spill write budget pin | — | — | queued |
| M0d | EXL3 matched switching controls (folded into M0b: needs llmp arms) | M0b | — | queued |
| M0e | Cross-schedule + nondeterminism bounds | — | — | queued |
| M0p | D-079 pre-registration (committed apart) | M0a–M0e | — | queued |
| M1 | D-055 acceptance runs | all | — | queued |
| M2 | A→B→A in `check:spark` with thresholds | M1 | TOOLS | queued |
| M3 | Named-client A→B→A + context-compacted release | B2, R5 | — | queued |
| D1 | Diagnostics: status, what-if, eviction explanations, management controls | R6, S1 | — | queued |
| D2 | Perfetto trace export | — | — | landed |
| W1 | Warm jobs (measure first) | P2 | — | queued |
| G1 | Discrete-GPU A→B→A (secondary, not an exit criterion) | P2, R5 | — | queued |
| F1 | Failures found on main (owner, 2026-12-15: pre-existing failures are fixed too): absent model-test artifacts and group lists, Gemma FailedPartialLoad, old-CTest guard, stale tools/tests | — | — | merging |
| F2 | Shared-set failures: cuBLAS route drift (F16 strided-batched threshold), exact-extent provisional bind, stale kernel-name tests, archive-lock isolation | — | kernels | review |
| F4 | Exact verify row invariance (decode measured-winner VecQ not row-invariant; gemma26 position-dependent) | — | kernels | building |
| F5 | Llama 3.2 Q8_0/Q4_K_M KL bound failures | — | kernels | building |
| F3 | ExLlamaV3 kept-kernel closure audit; Gemma mixed vs homogeneous arms | — | — | building |

Critical path: R0 → R3a–d → R4 (also P1, R1, R2) → R5/R6 → M0b → M0p → M1.
