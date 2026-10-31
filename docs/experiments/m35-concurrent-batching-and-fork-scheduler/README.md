<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Spike 56: M3.5 Concurrent Batching, Copy-on-Fork Branches, and Throughput-First Agent Workload Schedule

This spike implements the concurrent batching, copy-on-fork branch scheduling, and multi-request agent workload simulation from `docs/plan.md` ("Throughput-first scheduling of concurrent work, within a starvation bound", owner 2026-10-20; `docs/decisions.md` D-102; `docs/flare-assessment.md`).

## Prospective Protocol

- **Protocol Path:** `/tmp/protocol-m35-concurrent-batching-and-fork-scheduler.md`
- **Protocol SHA-256:** `46735b91a282d85bfa3c41e6d994869460bd46f1a3179acde27974868cb41e70`

## Components Implemented

1. **Compatible Group Batching & Starvation-Bounded Aging (`SelectCompatibleCohortGroup` in `src/scheduler/cohort_schedule.{h,cc}`)**:
   - Manages batch admission across heterogeneous requests: text LLMs, prefill-only decision heads (`Clef`, `Clef-flash`, `Clef-Omni`), and diffusion workloads (`Ming`, `H3`, `SD WebUI`) with resolution / aspect ratio compatibility groups.
   - Enforces `max_batch_size` and `memory_budget_bytes` limits.
   - Prevents continuous fast-arrival groups from starving other workloads via calibrated wait aging (`waited_seconds >= starvation_bound_seconds` triggers `aged_preemption = true`).
   - Elects `fork_leader_index` when candidates share identical non-zero `prefix_hash` and `prefix_tokens > 0`.

2. **Copy-on-Fork Prefix Row Savings (`ComputeCopyOnForkPrefillRows` in `src/scheduler/cohort_schedule.{h,cc}`)**:
   - For agent workloads spawning $k \ge 2$ parallel reasoning or tool-calling branches sharing a system prompt or conversation history:
     $$\text{Saved Prefill Rows} = (k - 1) \times \text{prefix\_tokens}$$
   - Allows the lead branch to compute the shared KV prefix once, forking state to follower branches.

3. **Multi-Request Agent Workload Schedule Simulation (`SimulateAgentWorkload` in `src/scheduler/cohort_schedule.{h,cc}`)**:
   - Simulates end-to-end execution across C2 and C4 concurrent agent workload profiles.
   - Evaluates:
     - Legacy unit-count scheduling (`waited >= 1`, `passed >= 12`)
     - M3.5 throughput-first schedule (standalone decode waves within starvation bounds)
     - M3.5 throughput-first schedule with mixed causal waves (decode rows riding inside prompt chunk transfers with low marginal latency)

## C2 / C4 Workload Comparison

Evaluated with $256$ generated tokens per member, $4096$ token chunk size, $1.4$ ms/token prefill recompute rate, and $25.0$ ms decode wave time:

### Scenario C2 (1 Generating Member + 1 8K Prompt)
| Scheduler Policy | Total Completion (s) | Worst Prompt Wait (s) | Worst Inter-Token Gap (s) | Prefill Units | Standalone Decode | Mixed Causal |
| --- | --- | --- | --- | --- | --- | --- |
| Legacy Unit-Count (`waited >= 1`) | 17.8938 s | 5.7594 s | 5.7594 s | 2 | 257 | 0 |
| M3.5 Throughput-First | 17.8688 s | 5.7344 s | 11.4938 s | 2 | 256 | 0 |
| M3.5 Mixed Causal Waves | 17.8763 s | 5.7382 s | 5.7382 s | 2 | 256 | 2 |

### Scenario C4 (2 Generating Members + 2 Prompts [4K & 8K])
| Scheduler Policy | Total Completion (s) | Worst Prompt Wait (s) | Worst Inter-Token Gap (s) | Prefill Units | Standalone Decode | Mixed Causal |
| --- | --- | --- | --- | --- | --- | --- |
| Legacy Unit-Count (`waited >= 1`) | 23.6532 s | 11.4938 s | 5.7594 s | 3 | 258 | 0 |
| M3.5 Throughput-First | 23.6032 s | 11.4688 s | 17.2282 s | 3 | 256 | 0 |
| M3.5 Mixed Causal Waves | 23.6144 s | 11.4763 s | 5.7382 s | 3 | 256 | 3 |

### Findings
- In both C2 and C4 scenarios, M3.5 throughput-first scheduling achieves strictly lower total completion time than legacy unit-count scheduling by prioritizing aggregate completion over rigid per-chunk interleaving.
- Under throughput-first scheduling, worst prompt wait and worst token gap remain strictly bounded within the $60.0$ s starvation bound.
- Copy-on-fork prefix sharing eliminates redundant prompt prefill computation across parallel agent branches (e.g., 24,576 rows saved across 4 parallel branches sharing 8,192 prefix tokens).

## Verification
- Unit test suite: `tests/unit/cohort_schedule_test.cc` (14/14 tests pass).
- Header & boundary checks: `tools/llmp_headers.py` and `tools/llmp_boundaries.py` pass clean (0 problems).
