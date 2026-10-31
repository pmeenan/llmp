<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Reduce Remaining Repeated Setup Graph Construction/Selection Cost (M3.5)

This experiment report documents the design, implementation, and verification of the M3.5 plan item **"Reduce remaining repeated Setup graph construction/selection cost"** (`docs/plan.md` lines 1060–1063; `docs/optimization-inventory.md` T96).

## Prospective Protocol Reference

- **Protocol Path:** `/tmp/protocol-m35-setup-graph-reuse.md`
- **Protocol SHA-256:** `6f079fc948a8bb1d2f8018046fab894c1681a1eb66fcae7259d6b2fd08ee9f39`

## Problem Statement & Architecture

In the unified M3.6 component engine, model setup probes multiple shapes (`setup_shapes`) to determine activation, scratch, pool, and staging high-water marks before allocating workspaces. Profiling identified three sources of redundant setup graph construction and planning cost:

1. **Redundant `BuildStep` loop in `PrepareComponentPlacement` (`src/runtime/component_build.cc`):**
   When a model speculates with a drafter (`draft_artifact != nullptr`), `PrepareComponentPlacement` previously iterated over all $N_{\text{setup}}$ shapes in `setup` and called `components::BuildStep(hold.spec, s.stage, s, ...)`, solely to map stage-1 weights/expert slabs and record `logit_width`.
2. **Per-call `InferenceScope` allocation and cold memoization (`src/ir/infer.{h,cc}`, `src/engine/component_source.{h,cc}`):**
   `ir::InferenceScope` created a fresh `InferenceCache` per `BuildWith` / `CommitBuffers` call and destroyed it on exit, discarding all memoized shape/stride inferences between consecutive probe shapes.
3. **Repeated greedy interval fitting and second-call physical placement (`src/planner/placement.{h,cc}`, `src/planner/plan.{h,cc}`, `src/kernels/common/step_program.h`, `src/engine/graph_plan.cc`, `src/kernels/ggml/lower.cc`, `src/engine/model_runner.cc`):**
   `planner::PlaceActivations` always executed an $O(N \log N)$ sort and $O(N^2)$ `FitIntervals` sweep, even when the total disjoint sum of all root extents was already below the running activation high-water mark established by `prefill_max`. Furthermore, `Lowering::PlacePhysical` was invoked twice per lowering (provisional and scheduled), re-running `PlaceActivations` even when the schedule did not drop any launches or change step node groupings.

## Implementation Details

### 1. Eliminating Redundant `BuildStep` in `PrepareComponentPlacement`
- Replaced the `for (const planner::StepShape& s : setup)` loop in `PrepareComponentPlacement` with a single `components::VisitWeightBindings(hold.spec, hold.tables, ...)` traversal.
- Stage-0 bindings record `logit_width` from the output head, while stage $\ge 1$ bindings place weights and expert slabs directly into `hold.place` and `hold.pitch`.
- This eliminates $N_{\text{setup}}$ full `ir::Graph` builds for every speculating model prior to `ModelRunner::Setup()`.

### 2. Cross-Scope `ir::InferenceCache` Reuse via `SharedCompilerAllowance`
- Moved `InferenceCache` declaration to `namespace llmp::ir` with generation tracking:
  - `generation_` counter in `InferenceCache` and `Entry::generation` in entry nodes.
  - `Reset()` increments `generation_` (wrapping to 1), clears hash chains and entry lists in $O(1)$ without reallocating table structures.
  - `SetBudget(limit)` dynamically adjusts memory limits, evicting oldest entries if necessary while bounded by `kMaxEntries = 65536`.
- Extended `ir::InferenceScope` with `InferenceScope(InferenceCache* borrowed, std::uint64_t budget_bytes)`. When borrowed, the scope adjusts the cache's budget, activates it on the thread, and restores the previous scope on exit without destroying or clearing memoized entries.
- Added `std::unique_ptr<ir::InferenceCache> inference_cache_` to `SharedCompilerAllowance`, allocated once during `Reserve()` when `total >= ir::InferenceScope::MinimumBytes()`.
- Both `ComponentStepSource::BuildWith` and `ComponentStepSource::CommitBuffers` borrow `o_.compiler->inference_cache()`, preserving memoized operator inferences across all consecutive setup probe shapes on the serving driver.

### 3. Checked Disjoint-Storage Bound and Physical Placement Reuse
- Added `std::uint64_t measuring_activation_floor = 0;` to `kernels::Addresses`.
- In `ModelRunner::Setup`, populated `measuring_activation_floor` with the running `activations` high-water mark for each probe shape after the initial shape.
- Threaded `measuring_activation_floor` through `planner::PlanOptions` and into `planner::PlaceActivations` as `skip_if_disjoint_at_most`.
- In `planner::PlaceActivations`:
  - Computed checked sum `disjoint_extent = sum(lives[i].bytes)` across all aligned root intervals.
  - When `!overflow && skip_if_disjoint_at_most > 0 && disjoint_extent <= skip_if_disjoint_at_most`, assigns consecutive non-overlapping `alignment`-aligned offsets in $O(N)$ with `extent = disjoint_extent` without running `FitIntervals`.
  - When `disjoint_extent > skip_if_disjoint_at_most`, falls back to exact `FitIntervals`.
- In `Lowering::PlacePhysical`:
  - On the second call (`scheduled_ == true`), verified whether any launch was elided (`physical_no_launch_`) with cleared reads. If no reads were cleared, `physical_steps_[k].nodes == plan_.steps[k].nodes`, and `physical_regions_ == plan_.regions`, reuses `placement_` and `unmaterialized_*` directly in $O(1)$.
  - Bounded `skip_if_disjoint_at_most` by passing `(!in_.token || in_.token->step.saves.empty()) && in_.addresses.measuring() ? in_.addresses.measuring_activation_floor : 0`.

## Verification & Falsification Evidence

1. **Unit Tests:**
   - `tests/unit/ir_test.cc`:
     - `BorrowedInferenceCacheReusesMemoizedInferencesAcrossConsecutiveScopes`: verified that a borrowed `InferenceCache` turns subsequent identical queries into cache hits with 0 misses across scope boundaries, and that `Reset()` clears entries and advances generation counter.
   - `tests/unit/planner_test.cc`:
     - `SkipIfDisjointAtMostAssignsDisjointOffsetsWhenWithinFloor`: verified that when `disjoint_extent <= skip_if_disjoint_at_most`, `PlaceActivations` returns valid non-overlapping 256-aligned offsets with `extent == disjoint_extent`; and when `disjoint_extent > floor`, falls back to exact `FitIntervals` matching `skip_if_disjoint_at_most == 0`.
   - `tests/unit/model_runner_test.cc`:
     - `MeasuresWithRunningActivationFloorAndRefusesToBindMeasurement`: verified that `ModelRunner::Setup` probes pass running activation floors to subsequent shapes, and that attempting to bind any measurement-only program at runtime fails with `"a measurement does not bind"`.

2. **Static Checks:**
   - `python3 tools/llmp_headers.py`: 0 problems.
   - `python3 tools/llmp_boundaries.py`: 761 files, 0 problems.
   - `git diff --check`: clean, zero trailing whitespace or conflict markers.
