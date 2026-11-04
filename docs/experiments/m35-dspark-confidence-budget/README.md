<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DSpark `conf_proj` Calibration Screen & Confidence-Budgeted Verification (M3.5 Spike 28)

This experiment report documents the design, implementation, and empirical verification of the M3.5 plan item **"DSpark `conf_proj` calibration screen and confidence-budgeted verification width"** (`docs/plan.md` lines 1954–1956; Spike 28; `docs/decisions.md` D-102 2026-10-20 amendment; [Flare](docs/flare-assessment.md#owner-decision-aggregate-completion-over-cadence)).

> **Status (slice 0h, 2026-11-03):** the plan item stays open. The confidence head runs on the CPU
> reference executor against its own scalar reference (no independent reference, not on the GPU),
> no calibration was measured on real target+DSpark rollouts, and `ChooseWaveConfidenceBudgets`
> is test support with no production caller.

## Problem Statement & Architecture

In speculative decoding with DSpark (DeepSeek V4's Markov block drafter), draft verification efficiency depends on selecting an appropriate verification row budget $k \in [0, D]$. Rather than relying exclusively on fixed or heuristically decaying acceptance rate models, DSpark checkpoints train an explicit confidence projection head (`conf_proj.weight`) that predicts token acceptance probability given the drafter's pre-norm collapsed hidden state and the Markov embedding of the previous proposal token.

This spike implements the end-to-end confidence pipeline:
1. **Pre-Norm Hidden State Carry in Sinkhorn Hyper-Connections (`hc.mix`):**
   In upstream DFlash / DSpark (`src/models/dflash.cpp`), the Markov confidence head takes the pre-norm stream sum (`sum` before RMSNorm and post-norm scaling) as `conf_inp`. We emit `carry = sum` at `Site::kFinalNorm` in `SinkhornEmit` when `carry_needed` is asserted, and feed it into the output block.
2. **Markov Confidence Head in Output Layer (`head.linear`):**
   Adds parameter `confidence` (boolean) and role `conf_proj` (weight shape $[W + R, 1]$ where $W$ is stage width and $R$ is Markov rank). For each draft row $i$, the head constructs features $[h_i; w_1[\text{prev}]]$, computes dot product with `conf_proj.weight`, applies sigmoid activation $\sigma(\cdot)$, and outputs row confidence scores $c_i \in (0, 1)$ via `FragmentOut::features` (shape $[1, \text{outputs}]$).
3. **Spec Composition Post-Configuration (`spec::ConfigureComposedConfidenceHead`):**
   Enables `confidence = true` and binds role `conf_proj` to `conf_proj.weight` on composed DSpark specs without modifying `DsparkMapping()`, ensuring existing frozen v1 spec digests (e.g. `ac3d1a4d...`) remain preserved.
4. **Causal-Prefix Confidence Admission (`AdmitDraftsByConfidence`):**
   Evaluates cumulative prefix confidence $C_i = \prod_{j=1}^i c_j \ge \tau$. Guarantees that token $i$ is admitted strictly using confidences $c_1, \dots, c_i$ from positions $\le i$, never reading future positions $j > i$, preserving exact target distribution invariance under speculative sampling.
5. **Verification Width Selection (`ChooseConfidenceVerifyRows` & `ChooseWaveConfidenceBudgets`):**
   Selects verification width $k \in [0, D]$ maximizing expected committed tokens per step cost $(1 + \sum_{j=1}^k C_j) / \text{cost}(k)$. For multi-slot waves, greedily allocates verify rows across concurrent slots in descending order of cumulative prefix confidence while marginal wave efficiency improves.
6. **Calibration Screen (`ConfidenceCalibration`):**
   Accumulates $(c, \text{accepted})$ rollout trials across 10 decile confidence bins in $[0, 1]$, calculating Expected Calibration Error (ECE), mean absolute confidence error (`avg_confidence_error`), and per-position empirical acceptance statistics.

## Implementation Details

### 1. Sinkhorn Pre-Norm Carry & Step Plumbing
- **`src/components/hc.cc` (`SinkhornEmit`):**
  At `Site::kFinalNorm`, emitted `carry = f.carry_needed ? sum : ir::TensorId{}` alongside `stream` and `narrowed`.
- **`src/components/step.cc` (`BuildStep` & `BuildComponent`):**
  Before emitting `instances->final_norm`, reset `flow.carry` and activated `carry_needed` when the output head is `head.linear` with `confidence = true`. In `BuildComponent`, set `.carry_needed = in.site != Site::kFinalNorm`. In `CheckRole`, admitted 1-column shapes across rank 1 and rank 2 representations.

### 2. Markov Confidence Head
- **`src/components/blocks.cc`:**
  - Added `confidence` to `kHeadParams` and `conf_proj` to `kHeadRoles`.
  - In `HeadShapes`: required `markov == true` when `confidence == true`, adding `Role(kConfProj, {0, 1})`.
  - In `Markov` / `HeadEmit`: validated `conf_proj` shape $[W + R, 1]$, extracted hidden state $h_i$ from `f.carry` (or fallback `rows`), concatenated with `row = b.GetRows(w1, prev)`, and computed $c_i = \sigma(\text{conf\_proj} \cdot [h_i; \text{row}])$, returning `features` in `FragmentOut`.
  - In `HeadReference`: evaluated inner products against `conf_proj` into `io.features_out`.

### 3. Model Spec Composition Helper
- **`src/spec/stored.h` & `src/spec/stored.cc`:**
  Implemented `spec::ConfigureComposedConfidenceHead(ModelSpec& model, std::string_view tensor = "conf_proj.weight")`.

### 4. Confidence Budgeting & Calibration Engine
- **`src/execution/confidence_budget.h` & `src/execution/confidence_budget.cc`:**
  - `ExtractDraftConfidences`: parses trailing F32 confidence floats from output bytes, validating bounds $[0, 1]$ and finiteness.
  - `AdmitDraftsByConfidence`: causal prefix thresholding.
  - `ChooseConfidenceVerifyRows`: single-slot expected efficiency optimization.
  - `ChooseWaveConfidenceBudgets`: multi-slot greedy marginal efficiency allocation (moved by slice 0f to `tests/support/wave_confidence_budget.h`: no production caller yet).
  - `ConfidenceCalibration`: decile binned ECE and per-position calibration tracking.

### 5. Verification on `spark`
- **Unit Tests:**
  - `tests/unit/confidence_budget_test.cc`: 7 comprehensive tests covering extraction, causal admission invariance, single-slot utility maximization, multi-slot wave allocation, and calibration metrics.
  - `tests/unit/components_dsv4_test.cc`: Added `MarkovConfidenceHeadMatchesItsReference` verifying graph execution vs reference with and without pre-norm carry.
  - `tests/unit/components_dsv4_models_test.cc`: Added `DsparkConfidenceHeadExecutesOnRealWeightsAndMatchesReference`, which loads the published DSpark v1 artifact (`e14bf29f...`) on `spark`, builds an 8-row draft step emitting $[1, 8]$ features (graph shape only), reads the real $[4352, 1]$ BF16 `conf_proj.weight` tensor and prefix rows of `markov_w1/w2` and the target `output.weight` from the shards, decodes them to F32, runs the `head.linear` graph on the **CPU reference executor** (`kernels::reference::Executor`, not the GPU) over a 32-row vocabulary slice, and checks that its confidences match `components::HeadReference` within `1e-5f` and feed `AdmitDraftsByConfidence` and `ChooseConfidenceVerifyRows`. This checks the head graph against the same component's scalar reference on real weights; it is not an independent reference, did not execute on the GPU, and measures no calibration (the `ConfidenceCalibration` decile screen on real rollouts, `F4`/`H2`, is not done).

## Test Results

All test suites executed natively on `spark` (`spark-c4e2`) and passed cleanly:
```
[==========] 7 tests from ConfidenceBudgetTest ran.
[  PASSED  ] 7 tests.
[==========] 23 tests from ComponentsDsv4Test ran.
[  PASSED  ] 23 tests.
[==========] 3 tests from ComponentsDsv4Models ran.
[  PASSED  ] 3 tests.
[==========] 1 test from ApprovalsModels ran.
[  PASSED  ] 1 test.
[==========] 45 tests from DecodingTest ran.
[  PASSED  ] 45 tests.
```
