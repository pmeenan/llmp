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

**Fix batches** (owner, 2026-12-16): pre-existing failures are fixed in batches, not one slice each. Failures a merge check finds go on one list; one fixer per batch (split only by non-overlapping area); one shared Spark copy per host, one build and one models run per affected group per batch; one adversarial review where kernels are touched, then one Astra + Gemini review of the batch; one commit `[M6] Fix pre-existing test failures (batch N)`. Batch 1: F1, F3, F5, F7, F9 (+F2, F4 if ready). Batch 2: F2/F4 if not in 1, F8 (+ Qwen3.8 joined-MTP, image and DSV4 once imported), F10, F11, F6.

**Review gates and merge builds** (owner, 2026-12-16, after an independent Gemini progress review): the full review chain (Opus adversarial, then Astra and Gemini) runs only on heavy-path slices (R3d, R4, R5, R6, P2, P4); plumbing slices and test-fix batches get one Gemini review plus the orchestrator's check. Batch merge checks build narrowed (`-DLLMP_CUDA_ARCHITECTURES=121`); the universal build runs at checkpoints (every 3–5 slices) and closeout. Scope unchanged: every M6 item stays, and every failure found is still fixed (correctness over a fast exit).

| ID | Slice | Depends | Groups | Status |
| --- | --- | --- | --- | --- |
| A1 | `/healthz` + `/readyz` on the chat listener | — | API | landed |
| A2 | Metrics snapshot + Prometheus exposition (new `runtime/metrics.*`) | — | — | landed a7598d40 |
| A3 | `/metrics` route + counter hooks; sparkDash card | A1, A2 | API, CORE(small) | landed ce575ac46 (sparkDash observation open) |
| B1 | Release state machine (lineage handles, close, suppression; host-only) | — | — | landed |
| B2 | Release on the wire (handle header, close route, compaction release; decision entry) | B1 | API | done (3d717a84f) |
| B3 | Request classes, streaming max queue wait, progress events (D-042) | — | API, CFG | done (Gemini: ship; hang hunt found and fixed progress starvation by keepalives; D-149 accepted by the owner 2026-12-17) |
| R0 | State-block sharing design + spike → chose per-tensor extent aliasing ([design](state-block-sharing.md)) | — | — | landed |
| R1 | Retention index (entries, identity, lookup, generations, grace, caps, expiry, miss reasons) | — | — | landed cd85caf8 |
| R2 | Retention claims in the catalog; D-050 M6 rows | R1 | CAT | landed a5e2ddbbc |
| R3a | VMM provider: several mappings of one backing, release guard, fake backend, GPU alias test | R0 | providers | landed c252511d0 |
| R3b | State contract: `ShareableExtents`, `ForkCopies`, byte-exact over every family's layout | R0 | model | landed |
| R3c | Catalog: shared state block charged once, places and holders; invariants (R2 claims attach) | R3a, R2 | CAT | landed 5d2c3dac4 |
| R3d | `LiveState`: adopt, publish, copy-on-write guard, `SpillTrack` | R3a–c | LLM | done (d278ba7e9) |
| R3e | Serving: branch regions decoupled from slots; peer pages / shared-prefix entries become forks; fork cost vs copy | R3d, R4 | LLM, CORE | split: R3e1 (forks share state blocks) done; R3e2a (branch regions: a fork's region moves to the restore rather than copying, a copy only when the move is refused; clear+next ~16.6 ms vs R3e1's 26–29 ms on EXL3) done; R3e2b next (time a MoE (Qwen3.8) fork's clear+next against R3e1's copy, rebinding routed plans if moving loses; the restore refused after a move) |
| R4 | Entries wired into serving (admission, publish at retirement, usage counts) | R1–R3, P1 | CORE, LLM | done (committed after 465aed169; queued-turn tracking → B2b) |
| R5 | Entry spill (block-granular, digest on restore, `S_spill`, write budget, storage scheduling) | R4 | LLM, CORE | split R5a/R5b (design: Gemini consult 3c90a378); R5a done 073277c27 (adv + Astra + Gemini, two fix rounds, fix-round re-check); R5b split: R5b1 (per-entry records, every spill write on the budget, pressure rule (observed reclaim, owner 2026-12-17); refused write-back drops and recomputes; relief credits measured occupancy drop and asks past the budget's excess) done; R5b2 (entries to/from the store; block-granular victim sizing, spill charge from catalog bytes) after R3e |
| R6 | Victim order + maintenance sweep, `M_state` caps | R2, R4 | CAT, CORE | review (builder done: victim order across classes, `M_state` full ceiling + `[memory] retained_state_gib`, cap ends by victim order, `SweepRetention` at maintenance and on reclaim, `kRetainedEntry` reclaim kind for detached blocks; R5b2 adds the entry spill to the take) |
| P1 | Per-model residency records (no behaviour change) | — | CORE | landed |
| P2 | Partial eviction in production (fix cold-arrival regression, drop flag, displacement record) | P1 | CORE | done (a42688a0f; restamp test → F19) |
| P3 | Per-model / disjoint-range workspace backing | — | PN | landed |
| P4 | Concurrent cohorts across resident models; all-resident control | P1, P3 | CORE | split: P4a (co-resident placements, per-model `loading`) done; P4b1 (per-model workspaces and interleaved lanes as an off-by-default arm: interleave lost to time-slicing at C1/C2; co-resident switch skips checks) done; P4b2 done (interleave without the drain measured no faster than time-slicing at C1/C2/C4 on three GB10 pairs, no unit actually overlapped: lanes and `execution.concurrent` removed, co-resident models time-slice, per-model workspaces kept off by default; switch skip stays off, its cold cell 3.4x a switching-policy follow-up); P4c (cross-model overlap; driver issues units without waiting, after F48) next |
| P5 | Swap pipelining + load order (explore, keep what pays) | P2 | CORE, PN | queued |
| S1 | Switching policies (priority-aware, run-to-completion, time-slicing), keys, per-alias overrides | — | CFG, scheduler | landed |
| S2 | Per-request switch breakdown (queue, paging, first-token compute, pauses, bytes) | S1, P1 | API, CORE | done (request_breakdown.h: parts measured at unit boundaries plus a signed remainder; log line, trace `breakdown`/`paged` spans, `llmp_request_part_seconds`; runtime-serving.md "Request breakdown") |
| S3 | B-while-A measurement under each policy | S2, P2 | — | done (`tools/switching_bench.py`, `m6-s3-time-2` on `spark-b`, 3 alternating blocks, over memory DeepSeek+Bolt and co-resident Bolt+Gemma 2, C1/C2: every policy as the plan says; default = time-slicing within a class, interactive B over background A in 3.9 s; over-memory pause round trip 4.6–5.0 s, 16 GiB; defaults stand, owner to keep; [README](experiments/switching-policies/README.md)) |
| M0a | Acceptance harness skeleton: frozen transcript, hashes, caps, seed, reference arms | — | TOOLS | landed |
| M0b | Budget/displacement measurement (`F`,`J`,`R`,`E`,`S`, `B_all`/`B_half`) | P2, R5 | — | queued |
| M0c | Spill write budget pin | — | — | done (pinned by R5a/R5b1: device-agnostic policy in retention-policy.md "Bounds and defaults", D-055 as amended 2026-12-17; `[memory] spill_write_gib_per_day` wired) |
| M0d | EXL3 matched switching controls (folded into M0b: needs llmp arms) | M0b | — | queued |
| M0e | Cross-schedule + nondeterminism bounds | — | — | landed (D-055 amended: quality, not exact match; floor RE-107 pending F20) |
| M0p | D-079 pre-registration (committed apart) | M0a–M0e | — | queued |
| M1 | D-055 acceptance runs | all | — | queued |
| M2 | A→B→A in `check:spark` with thresholds | M1 | TOOLS | queued |
| M3 | Named-client A→B→A + context-compacted release | B2, R5 | — | queued |
| D1 | Diagnostics: status, what-if, eviction explanations, management controls | R6, S1 | — | queued |
| D2 | Perfetto trace export | — | — | landed |
| W1 | Warm jobs (measure first) | P2 | — | queued |
| G1 | Discrete-GPU A→B→A (secondary, not an exit criterion) | P2, R5 | — | queued |
| F1 | Failures found on main (owner, 2026-12-15: pre-existing failures are fixed too): absent model-test artifacts and group lists, Gemma FailedPartialLoad, old-CTest guard, stale tools/tests | — | — | landed (fix batch 1) |
| F2 | Shared-set failures: cuBLAS route drift (F16 strided-batched threshold), exact-extent provisional bind, stale kernel-name tests, archive-lock isolation | — | kernels | done; batch 2 (MMF to 16 cols, measured fold crossover) |
| F4 | Exact verify row invariance (decode measured-winner VecQ not row-invariant; gemma26 position-dependent) | — | kernels | landed (fix batch 1) |
| F5 | Llama 3.2 Q8_0/Q4_K_M KL bound failures | — | kernels | landed (fix batch 1) |
| F3 | ExLlamaV3 kept-kernel closure audit; Gemma mixed vs homogeneous arms | — | — | landed (fix batch 1) |
| F6 | Capability gating in the ExLlamaV3 build and MoE dispatch (hard-coded `121-real`; `PickWide` on the Blackwell class) | — | kernels | done; batch 2 (patch 0037, MoeCoopDevice, BlockScaledMmaRuns; selections unchanged; RE-117) |
| F7 | Qwen3.8 serving tests pin importer-output `manifest.json` bytes (stale after a same-ID re-import) | — | — | landed (fix batch 1) |
| F8 | `GemmaNativeV1ServingGpu` fails on main (approved recipe check on Gemma 4; Gemma 3 frozen digests) | — | — | landed (fix batch 1) |
| F9 | `test_fast_abba` fails under host load (negative slope from stub timing) | — | — | landed (fix batch 1) |
| F10 | Wall-clock asserts in the shared set (conditional-graph gap, NVFP4 cancel guard, autotune timing) | — | — | done; batch 2 (timing label + deterministic coalescing seam) |
| F11 | Gemma 3 default verify differs between 2 and 4 rows (`MultiRowStepsAreInvariantBitForBit`) | — | kernels | done; batch 2 (re-gated on quality, bounds-v6) |
| F12 | Gemma2 JoinedPromptsPastTheRing intermittent (heads/state between servers, history after restart) | — | LLM | done; batch 2 (autotune re-race flipped execution identity → kept conversations refused on restart; workload-keyed cache) |
| F13 | Gemma 2 independent quality evidence after F8's digest re-record (rerun cb410f9c5's llama.cpp qgate) | F8 | LLM | landed (fix batch 1) |
| F14 | Model tests blocked by missing host inputs (gemma3-depth ids.i32, m35-p5 h264 video, Gemma 4 artifacts on spark-b): inventory and restore from recipes | — | TOOLS | done; batch 2 (references/ found wiped 2026-11-30 on both Sparks; p5, docin2c, p6a forced1 restored) |
| F15 | Restore remaining model-test references (m35-p4/p3a3/audio3/p3b1b/p1c/p5c/p6a f32cuda/ink3, qwen-image native, qwen2-oracles, q4-head) and missing artifacts; guard cleanups against deleting test inputs | F14 | TOOLS | done; batch 2 (models tests skip when model absent; refs restored where recipes match; corpus256 skip — to revisit) |
| F16 | F8 follow-ups: other bit-for-bit request comparisons (gemma4, dense, qwen38 serving), Qwen3.8 frozen digests, Qwen3.8 footprint budget cap, joined-MTP owner rows | F8 | LLM | done; batch 3 (fixtures pin history_rows=0 and verify widths; startup cap reaches weight placement; MTP domain counts catch-up prebuild; qwen38_gguf digests re-recorded with quality evidence; RE-114; needs F12) |
| F17 | Qwen2 fp16/Q8 and EXL3 frozen digests stale since M3.5 (state/spill-continuation digests at position 32): quality vs independent truth, then re-record | — | LLM | done; batch 2 (re-recorded; fp16 closer to FP32, EXL3 within bounds; RE-116) |
| F19 | P2 follow-up: a test that fails without the incoming-plan restamp of the aging fix (larger GPU pair or a CPU server-level test); remove the restamp only with a re-gate | P2 | CORE | done; batch 6 (no Server fake exists, so a Gemma pair GPU test: A plans 14 shapes past its floor, sits idle through 64 reclaims while B's last request records its weights; without the restamp the room for A's return takes 3 (Gemma 2) and 5 (Gemma 3) of A's plans, with it B's weights; restamp kept; A plans until two average plans lie past its floor) |
| F20 | Logits not bit-identical across fresh processes at a fixed composition (M0e, RE-107; tuning-cache pin does not fix): find the first divergent op and make it reproducible (rule 11 invariant) | M0e | kernels | done; batch 3 (cause: timed choices — startup tuner race and history-draft verify schedule; bitwise at a fixed composition; regression test; RE-107 text) |
| F21 | Remaining arch/SKU gates outside the capability probe (GGML `GB10` checks, GB10 tuning tables, upstream EXL3 cc classes, `121a-real` build lists, GB10-assuming tests) | F6 | kernels | done; batch 3 (predicate in execution/registry.h; device_features.cuh; decode/PDL/cluster sites; cuBLAS FP64 truth; 19 sm_86 GB10-planning tests skip without sm_121 code; vecq sm_121a fatbin 3.4 to 6.4 MB) |
| F22 | `exl3_selected` `Mxfp8DenseSiblingSharingParity` flake: standalone reference returned all zeros once in 7 GB10 runs (again 2026-12-17 under a shared GPU) | — | kernels | done; batch 3b (test race: legacy-stream memset vs non-blocking product streams; 326/1000 → 0/1000 under load; RE-089) |
| F23 | Unrecoverable test references (F15): regenerate `corpus256.i32le` with a committed recipe and re-pin `Corpus256Scores*` against ExLlamaV3; Gemma 4 `hf`/`hfq` and audio `hft*` reruns that miss their pinned hashes; `audio3-e4b-hf`; Qwen-Image `ref1`; `qwen-q4-head`; chat-template corpus | F15 | TOOLS | queued; Qwen-Image `ref1` and the chat-template corpus restored 2026-12-17 on both Sparks (RE-113; `collect.py` now pins revisions); `ImageGenerationGpu` now runs and fails 6 of 7 cases at main (see RE-113); rest open |
| F24 | DeepSeek V4 cannot start on defaults: the derived `history_rows` clamp (component_build) ignores ring cells a verify saves ("a verify of 16 rows writes layer 2 state compressed_kv's 8 cells twice"); clamp by saved ring cells (`state_contract` `WritesFor`) without over-clamping unsaved conv rings (Qwen3.8) | F16 | LLM | done; batch 3 (model::VerifyRowsBound; DSV4 derives 7; Qwen3.8 unchanged; 3 DSV4 kept-restart tests to rerun with F20 on the batch-3 tree; DSV4 is not staged on either Spark (2026-12-17), so they run at the next DSV4 staging, M0b at the latest) |
| F25 | Fix batch 2 regressions in the combined merge check: GGML physical binding no longer refuses an overlapping/misaligned weight (provisional bind, RE-100); Wave7C MLA routing expectation vs measured MMF route; Qwen-Image published pipeline admitted without approval on spark-b | batch 2 | kernels | done; with batch 2 (final-binding overlap refusal; Wave7C test follows the measured MMF rule; Qwen-Image VAE approval re-pinned to the 226-tensor import) |
| F26 | `models-split` jobs each run `mise run test`, which configures and builds, so groups admitted side by side race in one tree when anything is stale (`discover_tests` JSON parse failures, missing `llmp-receipt.json`); jobs should run CTest on the prebuilt tree only | — | tools | done; batch 3 (tools/build test --no-build; models-split checks built tree; f26.patch) |
| F27 | Post-batch-2 models failures on spark-b: Nemotron Bolt-74B / Super-VL-120B import expects `nemotron_h`, gets `nemotron_h_omni`; `ImageSpatialGpuTest`/`ImageTimestepGpuTest`/`ImageWholeVaeGpuTest`; Inkling golden skips not expected; chat-template corpus absent (ChatCorpus x4); Gemma2 restart tests come back with empty history (since merge b3); `approvals_models_test` spec-digest mismatches for `mistral4-mxfp4_moe` and `deepseek-iq2xxs`; audio/vision/TTS/decision/history-rows/drafter/digest failures from the `other`/`dense` rerun (list: scratchpad f27-failures.md) | batch 2 | mixed | done; batch 3b (F27a: refs restored, stale pins, Breeze recipe, vision drain with plain decode, GGML patch 0033 direct F32 conv2d; F27b: stale expectations, approval and Qwen2 re-pins; DSF-3 bound re-derivation refused → F35; Qwen3-TTS → F34; Qwen-Image ref1 and chat corpus → F23) |
| F28 | sm_86 `DecodeGpuTest.WideVectorProductsKeepTheOneRowBits`: FP8 per-tensor rows=8 differs from one row by 1 ulp (invariant or truth gate?); no-PTX narrow builds: GB10-planning tests need the same skip | F21 | kernels | done; batch 3b (real bug: sm86 FP8 vector kernel rounded differently from the templates (D-092 row invariance); rows-4 block128 K5120 N10240 0.926x on 3080 Ti → F29; no-PTX narrow skips not done) |
| F29 | sm_86 FP8 block128 rows-4 dispatcher: wave-aware instance choice (K5120 N10240 0.926x after F28: 5 blocks/SM gives 1.6 waves on 80 SMs) — bound by the measured crossover, not a shape list | F28 | kernels | queued |
| F30 | Legacy-stream `cudaMemset` without a wait in GPU tests whose work runs on non-blocking streams (F22 audit: component_runner_qwen2_exl3_gpu, cuda_graph, dsv4_fast, exl3_mxfp8_gpu, ggml_exl3_ops, ggml_ext_ops, ggml_ops, hc_sinkhorn_gpu, kda_gpu, qwen38_fast, qwen38_ops) | F22 | tests | done; batch 3b (tests/support/legacy_stream.h AwaitLegacySetup in 9 files; FusedRouteIds plans for the device under test) |
| F31 | `ServerTest.KeepalivesDoNotGrowAPausedReadersOutput` fails on `wsl` (also on HEAD): WSL2 loopback buffers absorb backed-up output so the reader never stalls; the test should wait until generation actually stops before asserting | B3 | tests | done; batch 6 (WSL2's first zero-window probe drains ~46 KB 100 ms into the pause and eight more advances run; the test polls until 500 ms pass with no advance or drain (WaitFor's ~10 s bound holds), then asserts the stream is still paused; wsl 100/100 and 30/30 under load, workstation 30/30; RE-128) |
| F32 | `tools/build` defaults on non-Spark hosts: 6 build jobs, `LLMP_CUDA_THREADS=1`, ctest -j 6, TMPDIR off tmpfs (owner, 2026-12-17; RE-095) | — | tools | done (Gemini: ship; list `inherits` + cross-preset test added) |
| F33 | clang-tidy errors in existing code `serving.cc` reaches: `serving.cc:2208` unchecked optional; `model_runner.h`, `paged_node.h`, `plan_cache.h`, `ple_rows.h`, `history_drafts.h`, `selected_operation.h`, `api.h`, `model_index_cache.h`, `serving.h:1439`, `spec/decision.h`, `spec/mapping.h` (found by R5a) | — | CORE, LLM | done (f33.patch; I checked; joins batch 3b) |
| F34 | `Qwen3TtsSpeechGpu.CodesPastOneCodecChunk`: 300-frame geometry metadata charge 12 MB over the 8 GiB cap (pre-M6; found by F27a) | — | media | done; batch 3b (c996e2ffe turned on layout sinking everywhere and `MetadataBound` charged sinking on ceiling node counts; now charged on built nodes: 115→79 MB; cap unchanged) |
| F35 | Clef Q8 DSF-3 text 5: D 0.00174 > bound 0.00158 vs F32 truth (llama.cpp 0.00053); passes at f6d5f00c9, regressed in M3.7 shared kernels; bound re-derivation refused, fix the cause (found by F27b) | — | kernels | done; batch 3b (no kernel regression: the gate's truth was llama.cpp's q8_1-activation path; re-gated on TD, a same-weights dequantized F32 truth, prereg rule unchanged, amendment 2; five bounds tighten; record 3 within our arms' spread vs TD; other Clef truths still owed → F38) |
| F38 | Correct the remaining Clef F32 truths built on llama.cpp's q8_1 path (`clef-q4_k_m-f32/`, `m35-p1-clef-decision-gguf-q8-0/f32/`, `m35-p1c-clef-images/clef-q4_k_m-f32/`) to dequantized TD truths, as F35 did; needs the Clef Q4_K_M artifacts staged | F35 | tests | queued |
| F36 | `tools/check` format and tidy steps are red tree-wide: clang-tidy fails 432 of 543 units sampled by F33 (tests, benchmarks, `kernels/ggml/*`, `api_output.cc`, `kernel_autotune.cc`, …), clang-format fails on HEAD (`serving.cc`, `model_runner.h`, …). Mechanical, touches most files: schedule in a quiet window (no open heavy slices), split by directory | — | all | queued (quiet window) |
| F37 | `tests/unit/CMakeLists.txt` passes escaped label strings (`"gpu\;gpu-discrete"`, ~1756, ~2662): cases may carry one joined label, so exact-label GPU selection misses them (found by batch 3a) | — | tests | done; batch 3b (13 direct multi-label registrations via `llmp_gtest`, 50 cases; RE-120) |
| F39 | Gemma 3 death test `UnprovenPreparationStopsServerBeforeOwnerDestruction` exits 62 (`Start()` fails in the child) when the whole binary runs in one process: the fast-style child forks a process whose earlier cases initialized CUDA | — | tests | done; batch 4 (threadsafe style set in the test; RE-123) |
| F40 | `Dsv4FastTest.Q51RoutedVecQVariant8And9BitExact` intermittent on GB10 (1 of 7 alone): the test launched the variants on the legacy stream without waiting for the Q8 quantize on the provider's nonblocking stream; kernels deterministic. Same gap in `ggml_ext_ops_test` `VecQVariant13WideRowsBitExactAcrossTokens` | — | tests | done; batch 4 (`Finish()` before the legacy launches; RE-121) |
| F41 | `CudaPagedNodeTest.AHungLeaseIsCancelledAndTheRequestOpensLater` fails in the loaded shared set: the healthy retry was judged by the test's 500 ms no-progress window (the runtime's is 10 min) | — | tests | done; batch 4 (hang tests' patience applies the short window only while the test holds its hang; RE-122) |
| F42 | `ImageGenerationGpu` 6/7 failing once ref1 returned (F23): stale VAE index and page-union pins (re-import keeps the encoder, `a2693222b`), P4a's co-resident growth vs a time-slice expectation (`85e9a98af`), pixel pin `c516212f` moved | F23 | tests | done (test-only: re-pinned index/page union; swap test on the single-resident control, ordinary Server expects co-resident; pixels re-pinned `5b50e57c` after ref1 quality 38.91 dB / 0.99452, 42.80 dB / 0.99674 vs FP32-DiT; RE-124) |
| F43 | Five `gemma4_serving_gpu` cases fail on GB10 at main: `FourOwnersInterleaved…` (26B/31B: chunk 1,024/256 against 4,096), `CapacityRefusalPreservesCompletedPrefix…` (26B/31B: no refusal), `JoinsOwnersBeyondEightK…/Gemma4E2B` (Start: MLA decode alignment) | — | kernels, tests | done; batch 5 (stale test since M3.7: fixtures set the pre-M3.7 1,024/256 chunks while the test asserts the served 4,096; envelope fixtures now set 4,096 (unset, the live chunk doubling moves it between compared runs) and the joined-decode check takes the read buckets' class; the pressure charge left the host floor's slack free: charge until 16 MiB stay free (RE-126); E2B's separate-V D512 one-head global layers were selected for the absorbed-MLA owner decode: selection now sees K/V storage roots (RE-125)) |
| F44 | `audio_quality` fails at Start on a busy host: "diagnostic budget cap exceeds the ordinary dynamic budget" (fixed 64 GiB cap beside a prepaid startup) | — | tests | done; batch 5 (server refusal correct; suite takes the automatic startup, under which the cap follows the dynamic budget (RE-126); ~25 other suites prepay beside fixed caps: follow-up) |
| F45 | `GgmlExtOpsTest.FusedMulMatQAddMatchesSeparateMmqAndAdd` aborted once ("Subprocess aborted", 1.03 s, no output) in a loaded `-j8` shared-set round (`m6-fb4-stest2`); 774 later runs clean; suspect a GGML allocation abort under unified-memory pressure | — | kernels, tests | done; batch 6 (no repro: 3,398 + 3,552 runs under 8- and 9-way load, compute-sanitizer memcheck/racecheck/synccheck clean; the job's full ctest log was deleted; GGML's CUDA errors are recorded and its scratch is pool-backed, and the only silent abort was the fixture's unchecked `.value()` under `-fno-exceptions`, now asserted with the provider's detail; RE-130) |
| F46 | Gemma death test `UnprovenPreparationStopsServerBeforeOwnerDestruction`: the child leaves a `gemma-engine-*` scratch directory (72 KB a run) | F39 | tests | done; in R5b1 (`4ec3e6db1`): the threadsafe child re-runs SetUp and exits without TearDown, so it now works in the parent's scratch (`LLMP_GEMMA_DEATH_TEST_SCRATCH`); batch 6's equivalent fix dropped at rebase; 0 directories left (batch 6 check) |
| F47 | About 25 GPU suites prepay startup (`diagnostic_startup_host_bytes`) beside a fixed diagnostic cap, which a busy host's dynamic budget refuses at Start (F44's cause) | F44 | tests | done; batch 6 (17 suites with caps of 24 GiB or more and `encoder_bench` take the automatic payment, so the cap follows the dynamic budget; kept prepaid: `gemma_engine_serving`, `qwen38_engine_serving`, `image_generation` (they test it or hold prepared images) and six suites whose 8/12 GiB cap is a tested bound the 9 GB parser loan does not fit under; `vision_qwen`'s towers prepay only when `LLMP_TEST_TOWER_CAP_GIB` sets a discrete arm's cap; RE-126 updated) |
| F48 | P4b2's `pipelined_hits` 0: why serving's decode never pipelined, what it costs, and whether two models' units can be in flight together (P4c) | P4b2 | runtime (tests, docs) | done (no product change): not the cooperative driver (with `history_rows` 0 the cohort claims 126 of 127 steps at C1/C4, as `Llm::Generate` does; Qwen2.5's heads are not the cause either) but `Llm::RunPlain`'s `!speculative_`, and history copies make nearly every model speculate by default; unpipelined plain decode costs 0.3-1.4% on Llama 3.2 1B (ABBA n=4, below 1.05x), pipelining history-only plain waves did not qualify; P4c design: split a unit at `Queue`/`Settle` (RE-129, [report](experiments/pipelined-decode-serving/README.md)); test `PipelinedServingGpu` |
| F49 | S3: DeepSeek V4 Flash over memory beside Nemotron Bolt took 34.6, 50.3 or 70.7 s of compute for the same 2,700 tokens with fresh prompts per cell (33.7–34.7 s with fixed prompts) | — | execution | done; batch 7 (not paging: per prompt, DeepSeek alone took 34 s on pangram text, 50 s on `0, 0, …` and 77–78 s on `NULL, NULL, …`; history drafts proposed one period of a short-period run (2 tokens) instead of 7: a continuation reaching the history's end now repeats its period; the same prompts 30.0–34.6 s; RE-133) |
| F50 | S3: Nemotron Bolt's C1 decode bimodal per server start (31–34 s or 39–41 s for 7,000 tokens), whatever the policy | — | engine | done; batch 7 (a cold first sample of a wider history-verify bucket stood as its cost and was never re-probed, so 3 of 8 starts verified 8 rows instead of 16: buckets settle at a second sample, keep the faster of their first two, unsettled ones are re-probed by their neighbours' prediction, persisted costs seed as one sample; 8 of 8 starts fast; RE-132) |
| F51 | S3: a warm-up switch B→A (Bolt → DeepSeek) refused once beside other jobs: "the incoming closure cannot fit without held extents" (503); not in 24 exclusive starts | — | runtime | open; batch 7 did not reproduce it (DeepSeek + Bolt at budgets 97, 99 and 102 GiB, the start guard's edge; S3's harness, `ts` and `guards`, 4 starts; Bolt + Gemma 2 at 25–30 GiB, and at 26 GiB beside another runtime decoding: every swap made room); the refusal now names its shortfall, the budget and the occupancy by kind (held, retained, idle, pinned, loading, evicting), so a recurrence shows which holds it; suspect: evictions in flight from an outside-pressure trim, which the room waits for only as an earlier activation's release tail |
| F52 | S3: one Mistral Small 4 (B) literal stream reached the client with no text chunk | — | runtime | done; batch 7, no runtime change (correct output: Mistral Small 4's plain greedy continuation of S3's 8,000-character raw-text prompt is 128 end-of-sequence tokens (first at log-probability −0.0005) on every route, streamed, non-streamed and with logprobs; under `ignore_eos` they render no text, as vLLM's `skip_special_tokens`; the merged harness already times such a stream by its first chunk; with history drafts the same request's output varies between runs, within measured near-tie sensitivity unchecked: follow-up) |
| F53 | `ImageGenerationGpu.ServerSwapsRetainStateAcrossImageGeometryGrowth` fails on spark-b since R5b1 (`4ec3e6db1`): Gemma state changed across the swap | R5b1 | tests | done (test-only: R5b1's value gate drops the six-token idle conversation at the time-sliced swap by design, so it is recomputed; the test now sets `recompute_ms_per_token = 1000` as R5b1's Gemma tests do, and checks the history survived and the write-back was counted before comparing digests; bisect `e7fe5014e` passes, `4ec3e6db1` and `e542f9345` fail; RE-134) |

Critical path: R0 → R3a–d → R4 (also P1, R1, R2) → R5/R6 → M0b → M0p → M1.
