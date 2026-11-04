<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Reference-Free Quality Tripwires Foundation

This foundation spike implements the reference-free quality tripwire tooling
and diagnostic protections defined in `docs/plan.md` ("Reference-free quality tripwires",
owner 2026-10-20, from DeepInfer §9 and Flare §10–11). These components provide
shared, family-agnostic tripwires for sampling uniformity, decoding-against-prefill
stability, blocking synchronization guards during step submission, discardable
re-map poisoning, and concurrent-lane GPU delay-injection stress.

## Prospective protocol

Prospective protocol (SHA-256 `4fb60bd0b2c1c69a7519e53c825e956dc7501e927a85aa6d98413f79089f9431`)
governs the scope and acceptance criteria before running.

## Implementation overview

*Status (slice 0h): what exists and what it is applied to.* `RandomizedPit`/`EvaluatePitUniformity`
(`src/execution/sampling.{h,cc}`) and the KL/top-1/top-10 metrics (`benchmarks/tripwire_metrics.*`)
are library functions exercised by `tests/unit/sampling_test.cc` on synthetic logits and seeded
rollouts; no job in this report applies them to a served model's rollouts, so "rollouts" in this report
means sampler draws in unit tests. `ScopedSubmitRegion` and `GuardBlockingDriverCall` are
in production paths (`src/engine/step_transaction.cc`, `src/kernels/ggml/launch.cu`, `cublas.cc`,
`src/kernels/exl3/recon_gemm.cc`). `LLMP_POISON_ON_REMAP` (`src/providers/cuda/cuda_device_memory.cc`)
and `LLMP_LANE_DELAY_CYCLES` (`src/kernels/ggml/launch.cu`) are off-by-default diagnostics.

1. **Sampler PIT/KS Uniformity Check on Unit-Test Rollouts (`src/execution/sampling.h`, `src/execution/sampling.cc`)**:
   - `RandomizedPit(logits, token, params, key, scratch)` computes the randomized
     Probability Integral Transform (PIT) $\sum_{v \prec \text{token}} p(v) + U \cdot p(\text{token}) \in [0, 1)$
     over the exact filtered distribution (`Distribution`) used by `Sample` and `VerifyDraft`.
     $U$ is drawn via Philox with stream $k\text{Stream} \oplus (\text{1ULL} \ll 62)$, ensuring
     independence from sampling and verification decisions. Tokens outside the kept
     support return `SamplingError::kInvalidParams`.
   - `KolmogorovSmirnovUniform(pit_values)` computes the two-sided Kolmogorov-Smirnov statistic
     $D_N = \sup_x |F_N(x) - x|$ over sorted PIT samples.
   - `KolmogorovSmirnovBound(n, alpha)` computes asymptotic critical values $c(\alpha) / \sqrt{n}$.
   - `EvaluatePitUniformity(pit_values, out_of_support, alpha)` returns a `PitKsReport`
     verifying zero out-of-support selections and empirical distribution uniformity.

2. **Full-Vocabulary KL, Top-1 Margin, and Top-10 Overlap Tripwire Metrics (`benchmarks/tripwire_metrics.h`, `benchmarks/tripwire_metrics.cc`, library `llmp_tripwire_metrics` since slice 0f)**:
   - `CompareLogitRow(ref_logits, cand_logits, vocab)` computes full-vocabulary
     $\text{KL}(P_{\text{ref}} \| P_{\text{cand}})$ in double precision, identifies
     `ref_top1` and `cand_top1`, calculates reference top-1 margin
     $z_{\text{ref}}(\text{top1}) - z_{\text{ref}}(\text{top2})$, and evaluates top-10
     set overlap via `Ranked`.
   - `SummarizeTripwireRows(rows, benign_top1_margin)` aggregates mean and maximum KL,
     minimum and mean top-10 overlap, and partitions top-1 disagreements: flips where
     the reference top-1 margin is within `benign_top1_margin` are classified as benign
     ties, while flips exceeding that margin increment `non_benign_top1_flips`.
   - `DeriveThreeWayBounds(noise_floor, safety_factor)` establishes tripwire thresholds
     from reference-versus-canonical noise measurements to gate decode-against-prefill checks.

3. **CUDA Provider Submit-Region Sync Guard (`src/providers/device_runtime.h`, `src/providers/cuda/cuda_device_runtime.cc`, `src/providers/fake/fake_device_runtime.cc`, `src/scheduler/services.cc`, `src/engine/paged_node_requests.cc`)**:
   - Thread-local submit region tracking: `ScopedSubmitRegion`, `InSubmitRegion()`,
     `SubmitRegionViolations()`, `ResetSubmitRegionViolations()`.
   - `GuardBlockingDriverCall()`: called before any stream/event/context synchronization
     or synchronous device copy. When invoked inside an active submit region, it records
     the violation and returns `cudaErrorNotPermitted` (`DeviceStatus(1)` in fake provider),
     preventing driver blocking in step dispatch paths.
   - Guarded region: the step job's non-capture submission in `src/engine/step_transaction.cc` (`ScopedSubmitRegion`); `DeviceService::Run` and `src/engine/paged_node_requests.cc` open none.

4. **Poison-on-Remap Diagnostic Mode & Concurrent-Lane (T15) Delay-Injection Stress (`src/providers/device_memory.h`, `src/providers/device_memory.cc`, `src/providers/cuda/cuda_device_memory.cc`, `src/providers/fake/fake_device_memory.h`, `src/providers/fake/fake_device_memory.cc`, `src/scheduler/commands.h`, `src/scheduler/pagein.cc`, `src/scheduler/services.cc`, `src/kernels/ggml/launch.h`, `src/kernels/ggml/launch.cu`, `src/kernels/ggml/executor.cc`)**:
   - `VmmProvider`: `SetPoisonOnRemap(bool)` / `poison_on_remap()` / `poisoned_remaps()` / `Poison(...)`.
     When active (default false; enabled via `SetPoisonOnRemap(true)` or `LLMP_POISON_ON_REMAP=1`),
     discardable extents (`BackingWork::discardable`) are filled with `0xa5` (`cuMemsetD8` on device,
     `std::memset` on host) upon allocation and upon lazy-handoff reuse.
   - `kernels::ggml::LaunchContext`: `SetLaneDelayCycles(std::uint64_t)` / `lane_delay_cycles()` /
     `lane_delays_injected()` / `InjectLaneDelay(lane, step)`. When enabled (default 0; set via
     `SetLaneDelayCycles` or `LLMP_LANE_DELAY_CYCLES`), a capture-safe 1-thread `clock64()` spinning
     kernel is launched on auxiliary streams (`lane > 0`) in `RunLanesRange` to expose race conditions
     or synchronization omissions under concurrent lane execution.

## Verification results on Spark (`spark`)

All declared tests were compiled natively on `spark` (`spark-c4e2`) and executed via
`spark-job` (exclusive GPU hold):

| Test Binary | Suites | Tests Run | Result | Notes |
| --- | ---: | ---: | :---: | --- |
| `sampling_test` | 10 | 29 | Pass | Covers 7 filter combinations, speculative draft verification, autoregressive rollouts, negative controls (perturbed $T=1.25$ and out-of-support refusal), identical rows, benign/non-benign top-1 margin classification, and derived three-way bounds. |
| `device_runtime_test` | 1 | 1 | Pass | Verifies `ScopedSubmitRegion` outside/inside violation reporting and `cudaErrorNotPermitted`. |
| `fake_device_runtime_test` | 1 | 1 | Pass | Verifies submit-region blocking guard on fake device provider. |
| `cuda_device_memory_test` | 2 | 2 | Pass | Verifies `SetPoisonOnRemap` fills discardable device allocations and host staging zones with `0xa5`. |
| `pagein_test` | 1 | 14 | Pass | Confirms no regression in scheduler page-in logic. |
| `cuda_pagein_test` | 4 | 18 | Pass | Validates VMM page-in, permutations, coalescing, and write-back. |
| `cuda_graph_test` | 2 | 8 | Pass | Validates graph capture and replay with concurrent lanes, `SetLaneDelayCycles(50000)`, and `SetPoisonOnRemap(true)` across swaps matching control bit for bit. |
| **Total** | **21** | **73** | **Pass (rc 0)** | Zero failures, zero skips across all 73 targeted unit tests. |

All default behaviors remain unchanged:
- `poison_on_remap()` defaults to `false`.
- `lane_delay_cycles()` defaults to `0`.
- Submit region guards only fail calls made within an explicit `ScopedSubmitRegion`.
