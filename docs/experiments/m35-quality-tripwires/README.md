<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Reference-Free Quality Tripwires

This work implements and validates the reference-free quality tripwire tooling
and diagnostic protections defined in `docs/plan.md` ("Reference-free quality tripwires",
owner 2026-10-20, from DeepInfer §9 and Flare §10–11). These components provide
shared, family-agnostic tripwires for sampling uniformity, decoding-against-prefill
stability, blocking synchronization guards during step submission, discardable
re-map poisoning, and concurrent-lane GPU delay-injection stress.

## Prospective protocol

Prospective protocol (SHA-256 `4fb60bd0b2c1c69a7519e53c825e956dc7501e927a85aa6d98413f79089f9431`)
governs the scope and acceptance criteria before running.

## Implementation overview

*Status (2026-11-23, complete):* In addition to the library primitives and unit
tests landed in the foundation spike, the shared CLI harness
`llmp_quality_tripwire` (`benchmarks/quality_tripwire.cc`) runs every served
LLM family unchanged through `rt::Server` / `rt::Llm` for both
decode-against-prefill (~1K tokens, teacher-forced or speculative draft+verify
when a drafter is attached, rescored by chunked prefill) and live-rollout
sampler PIT/KS uniformity, with optional declared-bounds JSON gating
(`--bounds`) and `--poison-on-remap`. `benchmarks/tripwire_metrics.{h,cc}` also
provides `KolmogorovSmirnovPValue`, `ParseTripwireBoundsJson`, and
`FormatTripwireBoundsJson` (covered in `tests/unit/sampling_test.cc`).
`ScopedSubmitRegion` and `GuardBlockingDriverCall` are active in production
step-submission paths (`src/engine/step_transaction.cc`,
`src/kernels/ggml/launch.cu`, `cublas.cc`, `src/kernels/exl3/recon_gemm.cc`).
`LLMP_POISON_ON_REMAP` (`src/providers/cuda/cuda_device_memory.cc`) and
`LLMP_LANE_DELAY_CYCLES` (`src/kernels/ggml/launch.cu`) remain off by default.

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

## Real served-model tripwire measurements on Spark (`spark`, 2026-11-23)

Executed via `llmp_quality_tripwire` (`benchmarks/quality_tripwire.cc`) on
published v1 artifacts in `spark:~/.local/share/llmp/artifacts` (`--gpu-functional`,
jobs `tripwires-models1` and `tripwires-poison1`, `context=4096`, `prompt_tokens=64`,
`decode_tokens=1024`, live-rollout PIT/KS `4 x 64 = 256` tokens at `T=0.8`,
`top_k=40`, `top_p=0.95`, `alpha=1e-4`, KS critical bound `0.139078`):

### Decode-against-prefill (1,024 tokens) and live-rollout sampler PIT/KS

| Family / Artifact | Mode / Speculation | Prefill Chunk | Mean KL | Max KL | Mean / Min Top-10 Overlap | Top-1 Flips (max ref margin) | PIT/KS Stat ($N=256$, OOS=0) | KS $p$-value | PIT/KS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `llama32-1b-q8_0` (Dense) | teacher | 4096 | `2.281e-4` | `3.832e-3` | `0.9815` / `0.8000` | `9` (`0.04971`) | `0.045180` | `0.6632` | Pass |
| `gemma4-e4b-q8_0` (Dense + SWA + KV-share + PLE) | teacher | 512 | `5.446e-3` | `4.011e-1` | `0.9582` / `0.6000` | `21` (`1.009`) | `0.045051` | `0.6667` | Pass |
| `qwen3.5-4b-nvfp4-gguf` (Hybrid GDN + Attention) | teacher | 4096 | `7.110e-4` | `3.877e-1` | `0.9910` / `0.7000` | `1` (`0.01161`) | `0.061021` | `0.2875` | Pass |
| `qwen38-27b-q4_k_m` + `qwen38-27b-dflash2-q4_0` (Hybrid GDN + Speculative DFlash2) | rollout (`236` steps, `1652` drafted, `788` accepted) | 4096 | `1.152e-3` | `4.685e-1` | `0.9737` / `0.6000` | `2` (`0.9647`) | `0.055181` (`138` steps, `966` drafted, `114` accepted) | `0.4068` | Pass |
| `gemma26` (MoE + SWA, Gemma 4 26B-A4B) | teacher | 1024 | `2.430e-1` | `2.020e+1` | `0.7697` / `0.0000` | `83` (`6.401`) | `0.051722` | `0.4898` | Pass |

- **Resolved tripwire finding — `gemma26` decode-against-prefill spread (2026-11-23):**
  `gemma26` passed live-rollout sampler PIT/KS (`ks=0.051722`, `p=0.4898`), and
  its initial decode-against-prefill run (`tripwires-models1`) flagged
  `mean_kl=0.2430`, `max_kl=20.20`, `mean_top10=0.7697`, `min_top10=0.0000`,
  `83` top-1 flips up to margin `6.401`. Follow-up bisection on `spark`
  (`g26-bisect1`–`4`, `g26-trace1`, `g26-fa2test`, `g26-poison1`, `g26-chunks1`,
  `g26-diag2`–`3`, `g26-bostest`, `g26-ref1`, `g26-match1`) eliminated every
  runtime/kernel defect class:
  - *Not SWA ring wrap (`sliding_window=1024`):* occurs already at `decode=32`
    (`pos=64..95`) and `decode=191` (`pos=64..254`).
  - *Not non-determinism, lane sync, or remap poisoning:* repeated runs are
    bit-identical (`g26-bisect3`: `mean_kl=1.681e-1`, `max_kl=11.59`, `75`
    flips on `6f5a27bb`), and both `LLMP_LANE_DELAY_CYCLES=50000` (`g26-diag2`)
    and `--poison-on-remap` (`g26-poison1`) are bit-identical.
  - *Not FA2 prefill (`K256w` / `SplitD512`) or `StepScoped`:* disabling FA2
    (`LLMP_DIAGNOSTIC_FA2_PREFILL=off`, 100% upstream GGML `fattn_mma`) gave
    slightly *larger* spread (`mean_kl=0.3487`, `max_kl=20.67`, `114` flips
    without BOS; `mean_kl=0.2332`, `max_kl=19.92`, `80` flips with `--add-bos`)
    than default `FA2=measured` (`0.1681` / `11.59` / `75` without BOS;
    `0.2233` / `14.48` / `78` with `--add-bos`), and `LLMP_DIAGNOSTIC_STEP_SCOPED=off`
    was bit-identical.
  - *Matched independent-reference check against upstream `llama.cpp`
    (`llmp-llamacpp-reference:20261103`, `--flash-attn on`, `--n-batch 2048`)
    on the same `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` checkpoint and 1,089-token
    `docs/experiments/m35-vq-verify-equivalence/inputs/passage.txt` (`doc-A`,
    `--add-bos`, rows `64..1087`, `g26-ref1` vs `g26-match1`):*
    - Upstream `llama.cpp` `ub1024` vs `ub1`: `mean_kl_lb=2.786e-1`,
      `max_kl_lb=11.20`, `mean_top10=0.8210`, `min_top10=0.0000`, `195` top-1
      flips, `max_flipped_margin=11.55`.
    - Upstream `llama.cpp` `ub256` vs `ub1`: `mean_kl_lb=2.881e-1`,
      `max_kl_lb=10.62`, `mean_top10=0.8217`, `min_top10=0.0000`, `206` top-1
      flips, `max_flipped_margin=6.015`.
    - `llmpalooza` `gemma26` (`chunk=1024`): `mean_kl=1.989e-1`,
      `max_kl=9.776`, `mean_top10=0.8529`, `min_top10=0.0000`, `138` top-1
      flips, `max_flipped_margin=3.892`.
    - `llmpalooza` `gemma26` (`chunk=256`): `mean_kl=1.751e-1`,
      `max_kl=8.135`, `mean_top10=0.8616`, `min_top10=0.0000`, `144` top-1
      flips, `max_flipped_margin=7.548`.
    - `llmpalooza` `gemma26-exl3-4.10` (`chunk=1024`): `mean_kl=8.375e-2`,
      `max_kl=3.624`, `mean_top10=0.8765`, `min_top10=0.3000`, `98` top-1
      flips, `max_flipped_margin=1.806`.
  - **Conclusion:** `gemma26`'s decode-vs-prefill spread is intrinsic
    batch-geometry sensitivity of `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf`
    (128-expert top-8 routing flips + quantized MMVQ-vs-MMQ tile order + Gemma 4
    layer cancellation, matching `tests/unit/data/gemma4/joined_rows.json`),
    and `llmpalooza` is tighter than upstream `llama.cpp` on every aggregate
    metric (`mean_kl` 29–39% lower, fewer top-1 flips, higher top-10 overlap).
    Added `--add-bos` and `--trace-rows <N>` diagnostic options to
    `llmp_quality_tripwire`.
- **Declared-bounds gating + `--poison-on-remap` (`tripwires-poison1`):**
  Running `llmp_quality_tripwire` on `llama32-1b-q8_0` with declared bounds
  (`max_mean_kl=5e-4`, `max_row_kl=1e-2`, `benign_top1_margin=0.1`,
  `min_mean_top10_overlap=0.96`, `max_non_benign_flips=0`) and
  `--poison-on-remap` (`LLMP_POISON_ON_REMAP=1`) reproduced identical metrics
  (`mean_kl=2.281e-4`, `9` benign flips, `0` non-benign flips, `ks=0.045180`,
  `p_value=0.6632`) and exited `0` (PASS).

### Poison-on-remap (`LLMP_POISON_ON_REMAP=1`) on swap, wave, and verify model tests (`tripwires-poison1`)

| Category | Test Binary & Filter | Tests | Result | Notes |
| --- | --- | ---: | :---: | --- |
| Wave + spill/restore | `dense_decoder_serving_gpu_test --gtest_filter="*Llama32_1B_Q8_0*"` | 2 | Pass | `mean KL(solo \|\| joined) = 0`, `max \|diff\| = 0.0000` across both owners. |
| Verify equivalence | `verify_equivalence_gpu_test --gtest_filter="Gemma4E4b/KvSharedVerifyEquivalenceGpu.VerifyRowsMatchDecodesAsTheReferenceBatchesMatch/e4bk4"` | 1 | Pass | `across_window_and_ring` `mean KL = 6.242e-7`, `below_window` `mean KL = 4.849e-7`, `0` argmax differs (2,048 rows). |
| Swap + workspace remap | `gemma_engine_serving_gpu_test --gtest_filter="Families/GemmaEngineServingGpu.PartialCachedSwitchReleasesRequestAndRetainsOtherWeights/gemma2:Families/GemmaEngineServingGpu.TheWorkspaceFollowsTheActiveModelThroughRefusalAndUndo/gemma2"` | 2 | Pass | Partial cached switch and workspace remap/refusal/undo pass with discardable extents poisoned on remap. |
