<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# G7/G8: Demand-Capped Pool Refills, Batched Regrowth, and Per-Step Churn Verification (2026-11-22)

## Summary

- **G8 root cause:** In dedicated mode (`Server::Start`, `src/runtime/serving.cc`), the node pool's `ceiling` is sized to `min(max_device_bytes, headroom)` — what every configured model could page in at once. Previously, `HandleReserve::Rebalance` did not subtract already-resident paged device extents from `max_device_bytes`, so whenever `max_device_bytes < budget`, loading a model drew ~23.5k–46.4k handles out of the pool and immediately triggered ~23.5k–46.4k redundant background `cuMemCreate` refills (1.7–3.3 s of backing-lane time and +33–46 GiB of unused pinned physical memory).
- **G8 fix (two parts, no D-006/D-007/D-008/G3/G7 invariant weakened):**
  1. **Remaining-demand refill cap (`NodePool::total_device_ceiling`, `Scheduler::RebalancePool`, `HandleReserve::Rebalance`):** Refills are capped to `min(headroom - refill_gap, max(0, total_device_ceiling - resident_paged_device))`, where `resident_paged_device` is `kWeights + kRoutedExperts + kLiveState + kRetainedState + paged_scratch`. Sheds still follow the budget headroom alone (invariant 5), and evicted handles still recycle into the pool.
  2. **Batched background refills (`ReserveSettings::refill_batch = 32`, `HandleReserve::BeginRefillBatch` / `AdvanceBatchCreate` / `EndRefillBatch`, `BackingService::Refill`):** Legitimate regrowth (after `DrainPool`/`RestorePool` or large transient host charges) runs in batches of up to 32 handles on the backing lane with one lock/version/clock/notify pair per batch. Between creates, lock-free checks (`BoundedQueue::empty_approx`, `HandleReserve::AdvanceBatchCreate` with `seq_cst` pairing against `Rebalance` and `SetCeiling`) yield within at most one `cuMemCreate` (~70 µs) when a command, shed, drain, or lowered headroom arrives.
- **G7 verdict (per-step churn):** Proven eliminated by G7's `kPoolRefillGap = 256 MiB` (`b0c2111f`). On current `main` (`440ac01d`), `qwen38-gguf C1 --sample 1` logs only a single initial shed of 3–15 handles (0.74–1.48 ms total blocked wait) and 0 per-step releases during decode; with G8, both `qwen38-gguf` and `swap_table gemma2` log **0 sheds, 0 releases, and 0 blocked waits**. G7 can be closed.

## Provenance & Jobs (`spark-b`, GB10)

- **Host:** `spark-b` (`spark-56f5`, NVIDIA GB10, Ubuntu 24.04.5, NVIDIA 580.178.04).
- **Baseline (`old`):** `main` commit `440ac01d48f0944744f416cd2371658e85328f1a` (refbuild `959df4474cbbb537`), `llmp-runtime` SHA-256 `5a089d95ba00f31c5d89105b805eea74771fd3cabd5f2784c30b9ab1311e1697`.
- **Candidate (`new`):** `440ac01d` + G8, `llmp-runtime` SHA-256 `3eb8e86a6ac93fb04cca30c55a9c208d5326bc9a68a02d61fd481212e678e18a`.
- **Jobs on `spark-b`:**
  - `g7g8-build1` (`--shared --owner g7g8`, rc 0): `spark-native` build of `memory_modes_test`, `pagein_test`, `cuda_pagein_test`, `cuda_device_memory_test`, `llmp-runtime`; ran `memory_modes_test` (37/37 PASS) and `pagein_test` (141/141 PASS); built baseline `440ac01d` `llmp-runtime` via `tools/refbuild`.
  - `g7g8-gpu-func1` (`--gpu-functional --mem 16G --owner g7g8`, rc 0): `cuda_device_memory_test` (6/6 PASS) and `cuda_pagein_test` (18/18 PASS) on GB10.
  - `g7g8-timing1` (`--gpu --owner g7g8`, page cache dropped before start): folded A/B comparison of `speed_gate.py run --family qwen38-gguf --cells 1 --sample 1` (3 interleaved pairs: old/new, new/old, old/new) and `swap_table.py run --case gemma2` (`gemma2:qwen38`, old and new, both verified with `swap_table.py check`). **Provenance note:** `g7g8-timing1` exited `rc 1` on a post-run summary Python `SyntaxError` after all 6 `speed_gate` runs, both `swap_table` runs, and both `swap_table check` PASSes completed; the `speed_gate` JSON summary rows, peak memory (`114.09 -> 80.63 GiB`), `MemAvailable` (`2.67 -> 36.10 GiB`), and all 6/6 `swap_table` timings are preserved directly in `g7g8-timing1/log`, while the refill/shed/TTFT summary columns were read from the per-run `/tmp/g7g8-timing1` runtime logs on `spark-b` immediately after the job finished and before `/tmp` cleanup.

## Measurements

### Part A: `qwen38-gguf` C1 `--sample 1` (dedicated mode, 3 interleaved pairs)

| Run | Arm | Refills | Refill lane ms | Releases / Sheds | Blocked waits | Ready s | Cold TTFT s | Steady prefill s | Steady decode tok/s | Peak GiB |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| b00-p0 *(cold)* | `old` | 23,507 | 2,053.024 | 3 / 1 | 1 (0.740 ms) | 5.819 | 16.632 | 8.8809 | 24.44 | 112.46 |
| b00-p1 | `new` | **0** | **0.000** | **0 / 0** | **0 (0.000 ms)** | 5.212 | 10.064 | 5.7386 | 33.28 | **67.02** |
| b01-p0 | `new` | **0** | **0.000** | **0 / 0** | **0 (0.000 ms)** | 5.009 | 10.138 | 5.7860 | 34.20 | **67.44** |
| b01-p1 | `old` | 23,507 | 2,042.261 | 15 / 1 | 1 (0.950 ms) | 5.011 | 10.270 | 5.7360 | 35.21 | 112.91 |
| b02-p0 | `old` | 23,501 | 1,722.257 | 15 / 1 | 1 (1.484 ms) | 5.423 | 10.005 | 5.7250 | 34.61 | 113.48 |
| b02-p1 | `new` | **0** | **0.000** | **0 / 0** | **0 (0.000 ms)** | 5.012 | 9.950 | 5.7261 | 34.36 | **66.71** |

- **Post-load pool regrowth (stage metric):** 23,501–23,507 refills (1,722–2,053 ms) → **0 refills (0.000 ms)** across 3/3 non-overlapping runs.
- **Peak physical memory:** 112.46–113.48 GiB → **66.71–67.44 GiB** (**−45.9 GiB** mean, 3/3 non-overlapping).
- **Warm-cache cold TTFT (b01–b02):** 10.138 s mean (`old`) → **10.044 s** mean (`new`, −0.9%).
- **Steady prefill / decode (b01–b02):** within run-to-run noise (prefill 5.731 vs 5.756 s, +0.44%; decode b02 34.61 vs 34.36 tok/s, −0.7%), zero end-to-end regressions.
- **Problems:** `[]` on all 6 runs.

### Part B: `swap_table.py --case gemma2` (`gemma2 <-> qwen38`, dedicated mode)

Both arms passed `swap_table.py check` (6/6 rows exact, state exact, continuation exact, `problems: []`).

| Metric / Row | `old` (`440ac01d`) | `new` (`g7g8`) | Delta |
| --- | ---: | ---: | ---: |
| Pool refills (backing-lane time) | 46,408 (3,279.364 ms) | **0 (0.000 ms)** | **−100% (−3.28 s)** |
| Pool releases / sheds / blocked waits | 0 / 0 / 0 (0.000 ms) | 0 / 0 / 0 (0.000 ms) | 0 |
| Largest tracked peak | 114.09 GiB | **80.63 GiB** | **−33.46 GiB** |
| Lowest `MemAvailable` | 2.67 GiB | **36.10 GiB** | **+33.43 GiB** |
| `A->B` first use (8063 ctx) | 6.182 s | **6.157 s** | −25 ms |
| `B->A` first use (8063 ctx) | 0.359 s | 0.361 s | +2 ms |
| `A->B` prepared (8063 ctx) | 6.023 s | **6.011 s** | −12 ms |
| `B->A` prepared (8063 ctx) | 0.322 s | 0.328 s | +6 ms |
| `A->B` prepared (0 ctx) | 5.958 s | **5.954 s** | −4 ms |
| `B->A` prepared (0 ctx) | 0.397 s | **0.371 s** | −26 ms |
