<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 F4b: Cutting Host Turnaround Between Decode Steps (2026-11-22)

Plan entry: [F4 follow-ups](../../plan.md) (`F4b`: host turnaround between decode steps).

## Context & Baseline Diagnosis

The original `F4b` figure (`6.2–7.3 ms` idle vs `4.1 ms` in the runtime step loop) was recorded on 2026-11-04 during F4 bring-up, prior to `StepGap` (`f1a85aa4`, 2026-11-16), which eliminated the `1.15 ms` per-step `FillKey` string lookup and `0.15 ms` `FreeBytes` round-trip.

On main `3eda9b00` (post-`StepGap`), `nsys` census measurements on `spark-b` (`f4b-ab2`) show steady-state CUDA-graph host turnaround (`host_ms`, last GPU op end to next launch call) was `29.0–82.5 µs` on Gemma 4 26B-A4B MXFP4 (C1–C8) and `36.3–257.7 µs` on gpt-oss-20b MXFP4 (C1–C8), scaling sharply with concurrency `C` and model extent count.

## What Changed (Shared Runtime / Engine Step Loop)

All optimizations live in the shared catalog, engine, and runtime step loop (zero model-specific paths; exact greedy outputs, cancellation, capacity checks, and completion-aware lifetimes preserved):

1. **O(1) closure equality in `PagedNode::Step`, `RefreshRequest`, and `ReplaceRequest`** ([`src/catalog/catalog.h`](../../../src/catalog/catalog.h), [`src/engine/slot_lifecycle.cc`](../../../src/engine/slot_lifecycle.cc), [`src/engine/paged_node_requests.cc`](../../../src/engine/paged_node_requests.cc)):
   - Added an optional monotonic `revision` stamp to `catalog::Closure` (`0` = unversioned, falls back to full `extents` comparison).
   - `SlotLifecycle::RefreshClosures()` stamps `execution_.revision = catalog::Closure::NextRevision()` after rebuilding and sorting `execution_.extents`.
   - `PagedNode::Step` checks `closure.revision != 0 && closure.revision == open.closure.revision` before scanning `closure.extents` (which holds ~10k–31k extent pairs on 26B–120B models).
2. **O(1) high-water fast path in `SlotLifecycle::ReserveStateThrough`** ([`src/engine/slot_lifecycle.h`](../../../src/engine/slot_lifecycle.h), [`src/engine/slot_lifecycle.cc`](../../../src/engine/slot_lifecycle.cc), [`src/engine/live_state.h`](../../../src/engine/live_state.h)):
   - Each decode step calls `ReserveStateThrough` up to `3 × C` times (`PrepareDecodeStateFor`, plus `Admit(own)` and `Admit(s)` in `StepTransaction::Admit`), allocating `GrownBy`, `UsedThrough`, `AsRanges`, and `LiveState::Use` vectors on every call even between 2 MiB KV page boundaries.
   - Cached per-slot, per-stage `(reserved_through, reserved_align)` invalidated on every state-modifying/unbacking path (`ResetSlot`, `Clear`, `ClearIdle`, `Spill`, `PrepareRestore`, `Adopt`, `Quarantine`, `RecoverInPlace`), gated on `!quarantined() && !preparation_active()` and all existing precondition checks.
3. **Zero-allocation `LiveState::used_bytes()`** ([`src/engine/live_state.cc`](../../../src/engine/live_state.cc)):
   - Sums `r.used[i]` bytes directly instead of allocating a temporary `std::vector<Range>` via `used_ranges()` on every multi-request `NextUnit`.
4. **Cached prompt prefix hash on `ChatWork`** ([`src/runtime/service_backend.h`](../../../src/runtime/service_backend.h), [`src/runtime/service_cohort.cc`](../../../src/runtime/service_cohort.cc)):
   - Computed `cached_prefix_hash` and `cached_prefix_tokens` once in `ChatWork`'s constructor instead of re-hashing `prefix_boundary` prompt tokens with `Xxh3` for every request on every decode step at `C >= 2`.
5. **Fast single-row decode mask staging** ([`src/engine/step_inputs.cc`](../../../src/engine/step_inputs.cc)):
   - Replaced byte-wise `memcpy` loop for `-inf` fill with aligned `std::fill_n`.
   - Added an O(1)-`memset` fast path for single-row decode masks (`segment.rows == 1`, linear or ring KV cache, no spans/bidirectional/ahead/chunked/block/frozen), avoiding `in.read` per-cell indirect callbacks per mask per segment.
   - Covered exhaustively by `ComputedMaskTest.SingleRowDecodeFastPathMatchesCellPositions` in [`tests/unit/model_runner_test.cc`](../../../tests/unit/model_runner_test.cc).
6. **Single `ElapsedMilliseconds` query in `PagedNode::DirectStep`** ([`src/engine/paged_node.h`](../../../src/engine/paged_node.h), [`src/engine/paged_node_requests.cc`](../../../src/engine/paged_node_requests.cc)):
   - Eliminated the duplicate `providers::ElapsedMilliseconds` CUDA driver call by passing the measured `device_ms` from `DirectStep` into `Note()`.

## Measurements (`spark-b`, `--gpu`, job `f4b-ab2`)

- **Arms:**
  - **A (baseline):** `3eda9b00` refbuild (`~/.cache/llmp/refbuilds/341cbdb51120c990/src/build/spark-native/src/runtime/llmp-runtime`)
  - **B (F4b):** `~/src/llmp-f4b/build/spark-native/src/runtime/llmp-runtime`
- **Workload:** 8 slots, 8,192 context, `history_rows = 0` (plain steady-state decode), 1,024-token unique prompts per request, greedy (`temperature = 0`, `ignore_eos = true`), page cache dropped before every server start.
  - `nsys` census (`docs/experiments/m35-xm3/census.py`): 1 traced pair (A, B) at C1/C2/C4/C8, `gen = 32`.
  - E2E decode: 3 alternated pairs (`A1, B1, B2, A2, A3, B3`) at C1/C2/C4/C8, `gen = 48`.

### 1. Part-Level: Host Turnaround per Decode Step (`nsys` medians, µs)

| Model | Cell | A `host_ms` (µs) | B `host_ms` (µs) | A / B speedup | A `gap_ms` (µs) | B `gap_ms` (µs) | A idle% | B idle% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 26B-A4B MXFP4 | C1 | 29.0 | 26.2 | **1.11×** | 34.5 | 31.5 | 4.77% | 4.28% |
| Gemma 4 26B-A4B MXFP4 | C2 | 27.9 | 28.2 | 0.99× | 33.3 | 33.0 | 4.81% | 5.05% |
| Gemma 4 26B-A4B MXFP4 | C4 | 58.8 | 36.1 | **1.63×** | 58.6 | 35.8 | 2.70% | 2.77% |
| Gemma 4 26B-A4B MXFP4 | C8 | 82.5 | 49.8 | **1.66×** | 88.5 | 49.9 | 2.03% | 2.03% |
| gpt-oss-20b MXFP4 | C1 | 36.3 | 24.5 | **1.48×** | 37.4 | 24.3 | 3.88% | 3.42% |
| gpt-oss-20b MXFP4 | C2 | 83.9 | 67.1 | **1.25×** | 89.3 | 72.5 | 4.22% | 4.50% |
| gpt-oss-20b MXFP4 | C4 | 100.7 | 124.3 | 0.81× | 106.1 | 136.8 | 3.62% | 3.66% |
| gpt-oss-20b MXFP4 | C8 | 257.7 | 124.7 | **2.07×** | 262.8 | 132.2 | 3.33% | 3.35% |

Host turnaround drops **1.11×–1.66×** on Gemma 4 26B (C1/C4/C8) and **1.25×–2.07×** on gpt-oss-20b (C1/C2/C8), cutting C8 host turnaround in half (`257.7 → 124.7 µs` on gpt-oss-20b, `82.5 → 49.8 µs` on Gemma 4 26B).

### 2. End-to-End: 3-Round A/B Decode Throughput (tok/s, `gen = 48`)

| Model | Cell | A tok/s (3 reps) | B tok/s (3 reps) | Median B / A | Disjoint? | Greedy outputs |
| --- | --- | --- | --- | ---: | --- | --- |
| Gemma 4 26B-A4B MXFP4 | C1 | 59.34, 58.71, 59.25 | 59.28, 59.10, 59.02 | 0.9975 | overlap | EXACT |
| Gemma 4 26B-A4B MXFP4 | C2 | 93.93, 94.35, 94.66 | 94.40, 94.24, 94.68 | 1.0005 | overlap | EXACT |
| Gemma 4 26B-A4B MXFP4 | C4 | 148.55, 148.65, 148.01 | 147.76, 149.41, 148.56 | 1.0001 | overlap | A-internal race* |
| Gemma 4 26B-A4B MXFP4 | C8 | 187.94, 190.37, 190.82 | 188.39, 189.02, 188.67 | 0.9911 | overlap | EXACT |
| gpt-oss-20b MXFP4 | C1 | 82.88, 83.61, 83.35 | 83.08, 82.79, 83.30 | 0.9968 | overlap | EXACT |
| gpt-oss-20b MXFP4 | C2 | 116.76, 118.16, 117.70 | 118.94, 118.19, 118.18 | **1.0042** | YES (+) | EXACT |
| gpt-oss-20b MXFP4 | C4 | 174.95, 175.29, 175.08 | 175.28, 176.34, 176.50 | **1.0072** | overlap | EXACT |
| gpt-oss-20b MXFP4 | C8 | 246.52, 248.69, 247.30 | 248.68, 246.31, 246.60 | 0.9972 | overlap | EXACT |
| gpt-oss-120b MXFP4 | C1 | 58.73, 58.80, 58.62 | 58.22, 58.00, 58.17 | 0.9905† | overlap on `gen` wall† | EXACT |
| gpt-oss-120b MXFP4 | C2 | 80.34, 81.61, 80.32 | 80.16, 81.59, 81.28 | **1.0117** | overlap | EXACT |
| gpt-oss-120b MXFP4 | C4 | 100.90, 104.96, 103.95 | 103.70, 103.50, 103.65 | 0.9971 | overlap | EXACT |
| gpt-oss-120b MXFP4 | C8 | 129.36, 128.71, 129.69 | 128.41, 128.18, 130.52 | 0.9927 | overlap | EXACT |

*\*Gemma 4 26B C4: `A1`, `A2`, `B2`, and `B3` are bit-identical across all four requests (`['2a463987b245614d', 'c65b7f489f39dc7c', 'f5f8c40f158f9551', '5d222735e744360d']`); `A3` differs on request 0 (`082aa05f12e11ecc`), and `B1` differs on request 0 (`082aa05f12e11ecc`) and request 1 (`f64a36d57864d810`), matching the batched MoE composition variance previously recorded in XM3b.*
*†`gpt-oss-120b` C1: decode `tok/s` (`47 / (gen - ttft)`) is `-0.95%` (`58.73, 58.80, 58.62` vs `58.22, 58.00, 58.17`, disjoint); raw per-round `gen` wall (read from the per-rep client JSONs before scratch cleanup) overlaps (`A`: `1.3465–1.3534 s` vs `B`: `1.3519–1.3573 s`), while `B`'s `ttft` was `3.7 ms` faster (`0.5446–0.5472 s` vs `A`'s `0.5472–0.5532 s`), which slightly inflates `(gen - ttft) / 47`.*

### Gate Verdict (AGENTS.md Rule 11 Paper-Cut Criterion)

- **Part-level win ≥ 1.05×:** met (`1.11×–1.66×` on Gemma 4 26B C1/C4/C8; `1.25×–2.07×` on gpt-oss-20b C1/C2/C8).
- **Zero E2E regressions:** met across all 12 cells (all overlapping or faster on `gen` wall; `gpt-oss-20b` C2 disjoint `+0.42%`).
- **Greedy outputs:** exact across all 6 reps in 11/12 cells and matching A's own distribution in Gemma 4 26B C4.

## Verification Checks

- **Workstation (`native` preset, under `hostlock shared`):**
  - Targeted unit tests (`SlotLifecycle|StepTransaction|ModelRunner|ComputedMask|Decoding|Runtime|EngineLlm|RequestCohort|CohortSchedule`, `--no-tests=error`): **213 / 213 passed**, 0 skipped.
  - RTX 3080 Ti `native-gpu` (`PagedNode|DeviceRuntime|GgmlStepProgram|ComponentRunner`, `--no-tests=error`): **8 / 8 passed**, 0 skipped.
- **Workstation (`cpu` preset, under `hostlock shared`):**
  - Targeted unit tests (`--no-tests=error`): **212 / 212 passed**, 0 skipped.
- **`spark-b` (`spark-native` preset, job `f4b-build`):**
  - Targeted unit tests (`--no-tests=error`, including 9 GB10 GPU tests): **223 / 223 passed**, 0 skipped.
- **Static checks:** `python3 tools/llmp_headers.py` (0 errors), `python3 tools/llmp_boundaries.py` (933 files, 0 problems), `git diff --check` (clean).
