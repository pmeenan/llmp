<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Mixed Prefill and Generation Waves for Speculative Models (M3.5 Spike 26)

This experiment report documents the design, implementation, and verification of the M3.5 plan item **"Mixed prefill and generation waves for every model"** (`docs/plan.md` lines 1942–1948; Spike 26; `docs/decisions.md` D-102 2026-10-20 amendment; [Flare](docs/flare-assessment.md#owner-decision-aggregate-completion-over-cadence)).

## Prospective Protocol Reference

- **Protocol Path:** `/tmp/protocol-m35-mixed-speculative-waves.md`
- **Protocol SHA-256:** `1ffeed5ce011d4dc7f9066325cdaf0fe382f88c33b23ae75a4f1ac491dd7a0b4`

## Problem Statement & Architecture

In earlier milestone versions, mixed causal waves (`Llm::RunCausalWave`) were restricted to plain (non-speculative) models (`!speculate_`). Speculating models (`speculate_ == true`) refused mixed causal waves in `supports_causal_waves()` and `src/runtime/llm_mixed.cc`, forcing prompt chunks and speculative generation to be scheduled in separate, disjoint waves.

Enabling speculating models to join multi-stream causal waves requires resolving several fundamental architectural requirements across the pipeline:
1. **Multi-Row Verify Shapes in Prefill Steps (`origin_phase == Phase::kVerify`):**
   Unlike 1-row `kDecode` segments, speculative verify segments span $1 + D$ rows (`rows <= max_verify_rows`), require full output heads (`outputs == rows`, `want_head == true`), and require dedicated admission in `step.cc`, `execution_contract.cc`, and `model_runner.cc`.
2. **State Mutation Invariants & Position Advancements:**
   In GDN and PLE blocks, verify segments in a prefill step must emit `f.step.Save(...)` snapshots rather than `b.CacheStore(...)` cache commits. In `StepTransaction::PrepareState`, rollback saves must be captured per-segment. In `StepTransaction::Publish`, positions must advance only for non-verify segments (prefill and decode); verify segments' positions and state commits must be deferred to `SlotLifecycle::Accept` / `DiscardVerify` during verdict judgment.
3. **Composed Wave Ordering & Recomposition:**
   `WaveComposer` must admit joining `kPrefill`, `kDecode`, and multi-row `kVerify` segments into a single `kPrefill` step. To maintain `ModelRunner::CheckShape` invariants (`s.slot > shape.segments[i - 1].slot`), segments and work items must be sorted in ascending order of `slot`. Pure verify waves must be demoted back to `kVerify` in `Finish()`.
4. **Orchestrator Verify Runner Callback:**
   `DecodingOrchestrator` runs drafters, builds verify work, executes the target verify, and judges verdicts. To allow verify steps to ride within mixed causal waves, `DecodingOrchestrator::Step` and `Speculate` must accept an optional `VerifyWaveRunner` callback that executes the verify work inside a composite `RunPromptWave` with prefill chunks.
5. **Adaptive Mode Selection & Drafter Catch-Up:**
   `Llm::RunPreparedCausalWave` must evaluate `AdaptiveWaveMode::Choose` across the total wave concurrency (`prompts.size() + generations.size()`). When `AdaptiveWaveMode` selects `kPlain`, generation units fall back to 1-row `kDecode` segments inside `RunPrefill`. When speculative mode is selected, `speculative_->Step(spec_work, verify_runner)` drives draft generation and verification in the mixed wave. Following successful prefill steps, `speculative_->CatchUpPrompt` updates drafter state.

## Implementation Details

### 1. `origin_phase == Phase::kVerify` Admission Across Components & Engine
- **`src/components/step.h` & `src/components/step.cc`:**
  - Added `std::optional<planner::Phase> origin_phase{}` to `SegmentRows`.
  - In `CheckShape`, admitted `*s.origin_phase == Phase::kVerify` when `shape.stage == 0 && shape.phase == Phase::kPrefill && !shape.row_invariant && s.outputs == s.rows && s.want_head`.
  - In `BuildStep`, guarded against rollback state writes per segment (`seg_verify`).
- **`src/components/blocks.cc`, `src/components/gdn.cc`, `src/components/ple.cc`:**
  - In `native_argmax`, admitted segments with `origin_phase == Phase::kVerify`.
  - In `GdnEmit` and `PleEmit`, checked `const bool seg_verify = verify || segments[s].origin_phase == Phase::kVerify;` to emit `f.step.Save(...)` for verify segments and `b.CacheStore(...)` for non-verify segments.
- **`src/engine/model_runner.cc` & `src/engine/execution_contract.cc`:**
  - Admitted `origin_phase == Phase::kVerify` on stage 0 prefill within declared verify limits (`max_verify_rows`, `max_owners`, `max_total_rows`).
- **`src/engine/step_transaction.cc`:**
  - In `PrepareState`, captured per-segment rollback saves for verify segments.
  - In `Publish`, advanced runner positions only for non-verify segments, leaving verify segments for `SlotLifecycle::Accept` / `DiscardVerify`.

### 2. Wave Composition & Readback Extensions
- **`src/engine/wave_composer.cc` & `src/engine/wave_composer.h`:**
  - In `DispatchPhase`, mapped `Phase::kVerify` to `Phase::kPrefill` when `mixed_causal && join_prefill && max_segments > 1 && stage == 0 && outputs == rows && want_head`.
  - In `Join`, admitted `first.phase == Phase::kPrefill || first.phase == next.phase`.
  - In `close()` and `ComposePrediction`, sorted `shape.segments` and `step.work` by ascending `slot`.
  - In `Finish()`, demoted pure verify waves back to `Phase::kVerify`.
- **`src/engine/batch_inventory.cc`:**
  - Admitted `pl::Phase::kVerify` in `PromptBatchInventory::Preview`.
- **`src/engine/prompt_wave.h` & `src/engine/prompt_wave.cc`:**
  - Extended `RunPromptWave` to accept optional `const WaveReadback& readback = {}`.

### 3. Orchestration & Serving Extensions
- **`src/engine/decoding.h` & `src/engine/decoding.cc`:**
  - Added `VerifyWaveRunner` callback type to `Step` and `Speculate`.
  - When `verify_runner` is provided, `DecodingOrchestrator::Speculate` delegates target verify execution to the runner callback, passing combined pending work, segments, and readback hooks.
- **`src/runtime/serving.h` & `src/runtime/llm_mixed.cc`:**
  - Removed `!speculate_` restriction from `Llm::supports_causal_waves()`.
  - Admitted speculative sessions in `Llm::RunCausalWave`, tracked decode calibration across committed tokens (`unit.kept.size()`), and applied results via `ApplySpeculative`.
- **`src/runtime/llm_execution.cc`:**
  - In `Llm::RunPreparedCausalWave`, calculated wave width as `prompts.size() + generations.size()`.
  - Handled plain decode fallback with 1-row `kDecode` segments inside `RunPrefill` when `AdaptiveWaveMode` selects `kPlain`, setting `unit.kept = {*token}` and `unit.drafted = 0`.
  - Handled speculative mode with `speculative_->Step(spec_work, verify_runner)`, properly initializing `verify_tokens_` and `want_rows_` via `device_for(unit)`.
  - Updated drafter history on completed prefill prompts via `speculative_->CatchUpPrompt(drafted_prompts)`.

## Verification & Test Results

All verification ran on `spark` (`spark-c4e2`) using `spark-job`:

1. **`execution_contract_test`:**
   - `MixedCausalAdmitsVerifyWhenDeclared`: passed.
   - All 7 tests in suite passed.
2. **`model_runner_test`:**
   - `MixedCausalCompositionAdmitsVerifyAndDemotesPureVerify`: passed.
   - Wave composer and model runner suite passed.
3. **`decoding_test`:**
   - `MixedWaveVerifyRunnerJudgesAndAdvancesAcrossPrefillAndVerify`: passed.
   - All 45 tests across 8 test suites passed.
4. **`engine_llm_test`:**
   - `MixedCausalWaveRunsSpeculativeVerificationWithPrefill`: passed (verified speculative multi-row verify runs inside prefill wave, drafters proposed and target verified, tokens accepted, drafter catch-up synced, and subsequent generation wave completed to `max_tokens`).
   - `MixedCausalWaveFallsBackToPlainDecodeWhenAdaptiveModeSelectsPlain`: passed (verified fallback to 1-row plain decode segment with `origin_phase == pl::Phase::kDecode` when adaptive mode forces plain, 0 drafted tokens, correct token generation).
   - All 56 tests in `engine_llm_test` passed without error.
