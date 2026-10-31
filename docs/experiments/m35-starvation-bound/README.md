<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Throughput-First Scheduling: Calibrated-Unit-Time Starvation Bound

This spike implements the calibrated-unit-time starvation bound foundation for concurrent
requests on a resident model from `docs/plan.md` ("Throughput-first scheduling of
concurrent work, within a starvation bound", owner 2026-10-20; `docs/decisions.md` D-102
2026-10-20 amendment; `docs/flare-assessment.md` "Owner decision: aggregate completion over cadence").

## Prospective protocol

Prospective protocol `/tmp/protocol-m35-starvation-bound.md`
(SHA-256 `64738ca91f18137e1732321aaa0a417c0d2414a219570fce3d82efc57ce1e35c`)
governs the scope and verification criteria before running.

## Implementation details

1. **Configuration (`src/config/node_config.h`, `src/config/node_config.cc`, `packaging/llmp.example.toml`, `docs/runtime-serving.md`)**:
   - Added `kDefaultStarvationBoundSeconds = 60` and `ClientConfig::starvation_bound_seconds`
     (`[client] starvation_bound_seconds`, valid range 1 to 2,592,000 seconds, default 60).
   - Documented in example configuration and serving architecture docs.
   - Tested parsing, defaults, and out-of-range rejection in `tests/unit/config_test.cc`.

2. **Cohort Scheduler (`src/scheduler/cohort_schedule.h`, `src/scheduler/cohort_schedule.cc`)**:
   - Replaced unit-count bounds with calibrated unit time:
     - `ScheduledMember::waited_seconds` tracks the accumulated wait time in seconds.
     - `NextCohortUnit(members, starvation_bound_seconds)`:
       - A generating member is due when `m.waited_seconds >= starvation_bound_seconds`.
       - A prompt member is aged when `m.waited_seconds >= starvation_bound_seconds`; among aged
         prompts, the one with the largest `waited_seconds` goes first, breaking ties by older
         `admitted`.
       - Shortest-remaining-first (`m.remaining`) with oldest-of-equals tie-breaking is preserved.
       - A started prompt about to finish (`finishing`, remaining $\le 256$ rows) goes before an
         aged prompt.

3. **Runtime Cohort Integration (`src/runtime/service_backend.h`, `src/runtime/service_backend.cc`, `src/runtime/service_cohort.cc`)**:
   - `NodeBackend` stores `starvation_bound_seconds_` initialized from configuration.
   - `ChatWork` tracks `waited_seconds = 0.0`.
   - Wait times accumulate strictly from calibrated unit costs without clock reads:
     - In single prompt units: `rows * (recompute_ms_per_token / 1000.0)`.
     - In causal/prefill waves: prompt rows prefilled $\times$ `recompute_ms_per_token / 1000.0`.
     - In decode waves: `ExpectedSeconds(Phase::kDecode, speculative ? 4 : 1, floors)`.
     - Stepped/completed members reset `waited_seconds = 0.0`.
     - Initialized/reset in `BeginChatGeneration`.

## Verification results on Spark (`spark`)

All unit tests compiled natively on `spark` (`spark-c4e2`) and passed with zero failures:
- `config_test`: verified default 60 s, custom 90 s parsing, and `starvation_bound_seconds = 0` rejection.
- `cohort_schedule_test`: verified shortest-first ordering, equal prompt progression, generating member wait bounds without premature interruption, long prompt starvation prevention across chunk sizes (512, 4096, 16384) and bounds (10.0, 60.0, 120.0), and finishing prompt priority.
- `llm_prompt_sessions_test`: verified wave selection with starvation-bound generating members.
- `api_test` and `llm_scores_test`: verified no regression in end-to-end serving and scoring.
