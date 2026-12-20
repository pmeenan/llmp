<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M6 record — Single-node concurrency, partial retention & switching

**Closed:** 2026-12-20 (`main` commit `f86942a40` prior to closeout commit).
Replaces the working `docs/m6-schedule.md` (deleted at closeout).

## Summary of outcomes

M6 delivered multi-model partial eviction, extent-aliased state-block sharing,
unified block-granular entry spill/restore onto `entries/`, switching policies,
request classes & release handles, `/healthz`/`/readyz`/Prometheus `/metrics`,
diagnostics & Perfetto trace export, explicit warm jobs, discrete-GPU A→B→A,
and D-055 acceptance across both Sparks.

## Landed tracks and evidence

- **Observability & diagnostics (`A1`–`A3`, `D1`, `D2`):**
  - `/healthz` and `/readyz` on the chat listener (D-145), Prometheus `/metrics`
    with vLLM-compatible + `llmp_` series (D-044), `/llmp/v1/node/` `status`,
    `what-if`, `evictions`, `priority`, `memory` (D-150), and Perfetto trace
    capture (D-147).
  - **A3 sparkDash observation (`df6a223`, `bb056566f`):** verified live against
    `llmp-runtime` on `spark-b` (`qwen2.5-0.5b-instruct-fp16.gguf`). On the vLLM
    `/metrics` path, every LLM card field populates live (`prefillTps: 1348.32`,
    `generationTps: 209–218`, `requestsRunning: 1`, `kvCacheUsage: 0.039 -> 0.048`,
    `ttftP95Seconds: 0.988`, `itlP95Seconds: 0.01`). Recorded upstream sparkDash
    finding in [docs/upstream/other.md](upstream/other.md) (`LlmProbe._probeIsOllama()`
    matches `/api/tags` ahead of the vLLM fallback).
- **Release handles, request classes & switching (`B1`–`B3`, `S1`–`S3`):**
  - Lineage-bound `llmp-continuation` handles on cohort and serial paths
    (covering queued turns at arrival), `POST /llmp/v1/continuations/close`,
    and `x-claude-code-context-compacted` release (D-148).
  - Request classes (`interactive`/`background`), streaming max queue wait,
    progress events (D-149), switching policies (`priority_aware` default,
    `run_to_completion`, `time_slicing`; D-069), and per-request breakdown
    (`S2`, `S3`, [experiments/switching-policies/README.md](experiments/switching-policies/README.md)).
- **State-block sharing & unified entry spill (`R0`–`R6`, `R5b2f1`–`R5b2f3`):**
  - Per-tensor VMM extent aliasing (D-146, [state-block-sharing.md](state-block-sharing.md)):
    retained entries outlive slots for per-position, packed snapshot-contract
    (Qwen3.8 hybrid, DeepSeek V4), multi-stage drafter (MTP/DSpark), and
    detached cross-scope `kPrefix` entries.
  - One durable block-granular, XXH3-checked entry spill store (`entries/`,
    pipelined on the storage lane, gated by the device-agnostic D-055 write
    budget and `S_spill`, plan-time shared-block group credit, D-105 amended).
    Retired per-slot durable spill files, `StateKeeper`, and `kept_record`
    (`be5d3754b`, −4,513 net lines).
  - Victim order + maintenance sweep + `M_state` (`retained_state_gib`) caps
    (`R6`).
- **Partial eviction, co-resident serving & swap pipelining (`P1`–`P5`, `W1`–`W2`):**
  - Extent-level partial eviction in production (`P2`), per-model residency and
    disjoint workspaces (`P1`, `P3`), co-resident serving and shared-pipeline
    host-overhead fixes (`P4a`–`P4g`: batched `SetAccess`, `5 µs` spin interval,
    lazy `RebindPlansOf`, fence-gated deferred graph destroy resolving RE-159;
    overlapped lanes kept off by default pending Llama 1B C2 crossover).
  - Deferred idle-time prewarm on by default (`P5b2`: up to 4.12× faster TTFT,
    `<= 0.151 s` stop latency; fixed RE-155 in `P5b1`).
  - Per-layer swap overlap & layer-sliced prefill (`P5c`, `P5c2`, `2470ea5b7`)
    and drafter-last loading & reclaim (`P5b4`, `f7112bf15`, 1.12×–1.50× TTFT
    wins on `dsd-bolt` with 4 short-reply wall cells slower) landed cleanly and
    stay off by default (`LLMP_DIAGNOSTIC_PER_LAYER_SWAP_OVERLAP=1`,
    `LLMP_DIAGNOSTIC_DEFERRED_DRAFTER=1`).
  - Explicit warm jobs (`/llmp/v1/node/warm`, `W2`, D-150; `W1` measured
    automatic idle warming does not pay).
- **Universal reference-spread gate rule (`F76`, `b0327c999`, D-151):**
  - Codified universal reference-spread grading (`tests/support/reference_spread.h`,
    D-151), resolved RE-156 (`Corpus256Scores*` 4/4 pass), re-pinned Gemma 4
    `-hfq` and `qwen-q4-head/operand-fixture-v3`.
- **Discrete GPU (`G1`, `045dfb6bd`):**
  - Verified bounded `budget_gib = 8` `swap-table` (12/12 exact & `state_exact`)
    and HTTP A→B→A + `entries/` spill + idle VRAM release (`6,784 -> 596 MiB`)
    on workstation RTX 3080 Ti (`sm_86`); fixed `budget_gib` clamping host
    startup cap on discrete GPUs (`StartupHostExecutionCap`).
  - Report: [experiments/m6-g1-discrete-gpu/README.md](experiments/m6-g1-discrete-gpu/README.md).
- **Acceptance (`M0a`–`M0e`, `M0p`, `M1`, `M2`, `M3`):**
  - **M0b/M0d (`cdad39609`):** measured `B_all = 5,376 MiB`, `B_half = 4,100 MiB`,
    `startup_host_bytes = 1,080 MiB`; 20/20 matrix cells valid; 16/16 EXL3+FP16
    switching controls bit-identical (0 token divergences).
  - **M0p (`520b4b467`):** D-079 pre-registration committed apart with owner's
    2026-12-19 D-055 amendment (lean `n = 6` exact 97.5% binomial order-statistic
    median gate split across both Sparks; full 72-rep p95 sweeps reserved for
    end-of-project or explicit request).
  - **M1 (`f416b621e`):** `m6-m1-o1` (`spark`, 8m46s) + `m6-m1-o2` (`spark-b`,
    10m26s) — **96/96 trials accepted, 0 correctness failures, 0 rejections,
    16/16 median cells PASS** (**2.49×–16.64× faster** than fastest valid
    matched reference; [m1-results.md](experiments/m6-acceptance/m1-results.md)).
  - **M2 (`30b70a675`):** wired `aba-check@<host>` into `tools/check` `spark`
    tier with M1-derived thresholds (`33/33` `test_check.py`, live `spark` run
    4/4 passed in 36 s).
  - **M3 (`f86942a40`):** verified OpenAI `/v1/chat/completions` and Anthropic
    `/v1/messages` A→B→A (`o1`/`o2`, `llmp-continuation`, `7,384–7,535` cached
    tokens, `0.144–0.214 s` return TTFT), `x-claude-code-context-compacted`,
    and `POST /llmp/v1/continuations/close`; caught & fixed a `retained_state_gib = 0`
    (`J-spill`) release bypass (`7/7` live HTTP checks,
    [m3-client-results.md](experiments/m6-acceptance/m3-client-results.md)).

## Closeout verification

- **Spark shared CTest sweep (`m6-wave-ckpt-test`, `spark`, `b095a23f3`):**
  **6,886 / 6,886 passed** (`-LE 'models|timing'`, 0 failures, 5 expected
  by-design skips, 6 `DISABLED_` timing benches).
- **Post-checkpoint slices (`M0b+M0d`, `M2`, `M3`):** verified with targeted
  `spark-b` build + `entry_spill_test` (22/22), `retention_serving_test` (31/31),
  `retention_release_test` (18/18), `ServiceDiagnostics.*` (12/12),
  `test_m6_*.py` (76/76), `test_check.py` (33/33), and live M1/M2/M3 Spark runs.
- **CPU-only portability build (`cpu` preset, workstation, `f86942a40`):**
  **1,365 / 1,365 targets built cleanly** (`rc 0`).
- **Boundary check (`tools/llmp_boundaries.py`):** 0 problems.

## Carried-forward open items (non-blocking for M6 exit)

- **F36 (tree-wide `clang-tidy` debt):** `clang-format` is now clean across all
  1,689 C++/CUDA sources (`tools/check`'s `format` step passes); pre-existing
  `clang-tidy` debt across ~432 units remains for a dedicated cleanup pass.
- **F75 / F78:** intermittent pre-existing issues waiting on next occurrence.
- **W2 remainder (M3.11):** conversation-state warming and CLI `llmp warm`.
- **P5c2 / P5b4 / P4g default-off arms (M7 / follow-up):** routed-MoE and dense
  `g4` slicing overlap (`P5c3`), long-reply speculative drafter re-enable
  (`P5b4`), and overlapped-lanes Llama 1B C2 crossover (`P4g`).
- **G1 full `mise run test -- native --gpu` sweep:** bounded A→B→A and
  `memory_modes_test` verified on RTX 3080 Ti; full discrete CTest sweep
  deferred due to workstation disk headroom (`22 GiB`).
- **`J-recompute` harness arm:** remains pending until a no-retention mode
  disables live-history reuse on partially retained models.
