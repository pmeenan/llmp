<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Warm-back in a tool round trip's idle gap (M6 W1)

Status (M6 W1, 2026-12-18): run (`m6-w1-time-2`, `spark-b`). **It does not
pay**: the gap is wholly idle, but the budget's free room in it is 0.005–0.35
GiB against the 7.4–7.7 GiB A's return reads back, so the gain bound is
1.0003–1.0254x, below rule 11's 1.05x in every cycle of both shapes. Nothing
is built for warm-back; plan.md's **Warm jobs** keeps the D-041 job surface.

## The question

plan.md's **Warm jobs** lead (2026-12-12, measure first): in single-node
over-memory A→B→A switching, once B's turn ends and the client runs its tool
(a round trip in which the GPU and the SSD may be idle), would a strictly
idle-only, spare-headroom, preemptible warm-back of the most recently
suspended model's (A's) evicted extents pay? Rule 11: a speed-only feature
runs only where it is at least 1.05x the better baseline and is never slower
anywhere; D-007: grants commit lazily, a warm-back never evicts useful cache
(B's weights and state, anyone's plans and graphs) to make its room.

The node sees a turn end the same way whatever its `finish_reason`
(`tool_calls`, `stop` or `length`): the request retires and its conversation's
state is retained for its continuation (R4). What a warm-back could use is
the time until the client's next request and the budget's free room then.

## What is measured

[`tools/warm_gap_bench.py`](../../../tools/warm_gap_bench.py) (tests in
`tools/tests/test_warm_gap_bench.py`). One server per shape and block, the
defaults (priority-aware switching, partial eviction, retention on), context
8,192 and 2 slots per model. After two short warm-up requests on each model
(B then A: both models' plans built, A resident), each cycle is a
tool-using client's A→B→A:

1. A's turn: a greedy chat completion (`/v1/chat/completions`, a system
   message and an 8,000-character user message, at most 64 tokens out).
2. B's turn: the same shape on B (the switch displaces part of A).
3. The tool gap: `--gap` 10 s from B's reply to A's continuation. One second
   after B's reply and one second before A's continuation, the node's status
   (`GET /llmp/v1/node/status`) and A's activation what-if (`POST
   /llmp/v1/node/what-if`), which change nothing (D-150).
4. A's continuation: the first turn's messages, its reply and a 1,200-character
   tool result (a `user` message), at most 64 tokens out: the return switch.

A trace capture (D-147) runs from before B's turn to after A's continuation.
Two cycles per server (fresh prompts per cycle, the same in every block),
3 blocks: n = 6 cycles per shape.

| Number | From |
| --- | --- |
| Gap, idle | B's `breakdown` span's end to A's return's `breakdown` span's start; idle is the gap less the union of every `unit`, `swap`, `page-in`, `page-out`, `reclaim` and `state` span inside it |
| Bytes to come back | the what-if at the gap's start: `read_bytes` + `restore_bytes` (A's weights and state its return would read; `create_bytes`, workspace made afresh, is not warmable) |
| Free room | the status at the gap's start: `free_bytes` (the budget's free room; unknown counts as none) |
| Warmable bytes | the lesser of the two: only free room is spare headroom |
| Return rate | the return swap's `read_bytes` over its `restore` and `page-in` parts |
| Price | warmable bytes at the return rate: the most a warm-back could take off A's return |
| A's return TTFT | A's continuation's `ttft_us` (arrival to first token, the swap inside) |
| Gain bound | TTFT / (TTFT − price) |
| Gain if all came back | TTFT / (TTFT − bytes to come back at the return rate): the counterfactual that would evict B to warm A, which D-007 and the plan forbid; reported to show what the headroom rule leaves |

### Shapes

Artifacts already imported on `spark-b` (nothing staged or imported for
this), S3's over-memory pair in both orientations:

- **`ds-bolt`**: A DeepSeek V4 Flash 0731 UD-Q2_K_XL (`a7d4b845…`, 91 GB),
  B Nemotron 3.5 Bolt 74B-A9B (`34b5d1ed…`, 21 GB). In S3 B's switch read
  7.5 GiB of weights and spilled 0.8 GiB of state; A's return read 7.7 GiB in
  0.73–2.03 s.
- **`bolt-ds`**: A Bolt, B DeepSeek: B's switch displaces most of what Bolt
  holds.

One `--gpu` job on `spark-b` (page cache dropped before it), a narrowed
`-DLLMP_CUDA_ARCHITECTURES=121` build of main (`0dd43ff8e`) with this
harness. A functional probe (one block, one cycle per shape) runs first to
check the harness end to end; its numbers are not the result.

## Decision bound (written before the run, D-079)

- **Warm-back pays** (Phase 2 builds it) only if, in some shape, the gain
  bound is at least 1.05 in every one of its 6 cycles and the idle time is
  at least the price in each (the bytes can be read inside the gap). The
  bound is an upper bound: a real warm-back adds its own bookkeeping and can
  lose its bytes to B's next turn, so a shape below 1.05 cannot clear rule 11
  however it is built.
- **It does not pay** if the gain bound is below 1.05 in every shape (any
  cycle below 1.05 counts against its shape). Then nothing is built for it;
  the numbers are recorded here and plan.md's item keeps the D-041 job
  surface (an explicit, capacity-constrained warm request with progress,
  status and cancel) as its open part.
- A gap that is not idle (any busy span inside it) is reported with what ran;
  it does not change the bound's arithmetic (idle time is what is left).
- A cycle with a problem (a failed request, a dropped trace event, a missing
  breakdown, no return swap) is discarded and reported.

## Results

`spark-b` (GB10, driver 580.196.07, CUDA 13.0), one exclusive job
(`m6-w1-time-2`, 2026-12-18, 8 minutes, page cache dropped before it),
narrowed build (`-DLLMP_CUDA_ARCHITECTURES=121`) of `0dd43ff8e` with this
harness (`llmp-runtime` sha256 `90d9ece9…`). The probe (step 1, one ds-bolt
cycle) was clean and agrees with the run. Every cycle clean: no failed
request, no dropped event, one return swap each. Mean [min, max] of the 6
cycles per shape; GiB and seconds.

| Shape | Gap | Idle | Bytes to come back | Free room | Warmable | Return rate, GiB/s | Price | A's return TTFT | A's paging | Gain bound | Gain if all came back |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ds-bolt | 10.03 | 10.03 (all) | 7.48 [7.43, 7.56] | 0.13 [0.13, 0.13] | 0.13 | 12.00 | 0.011 | 2.257 [1.618, 3.036] | 1.253 [0.709, 1.976] | 1.0052 [1.0035, 1.0066] | 1.445 [1.256, 1.617] |
| bolt-ds | 10.08 | 10.08 (all) | 7.56 [7.45, 7.65] | 0.12 [0.005, 0.35] | 0.12 | 12.37 | 0.010 | 1.204 [1.136, 1.284] | 0.762 [0.731, 0.783] | 1.0086 [1.0003, 1.0254] | 2.037 [1.925, 2.121] |

- **The gap is idle.** No unit, swap, page-in, page-out, reclaim or state
  span fell inside any of the 12 gaps: GPU and SSD idle for the whole round
  trip. The status and what-if at its end matched its start in every cycle
  (nothing moved).
- **There is no spare headroom to warm into.** B's switch makes exactly the
  room B's closure needs (`SizeSwapRoom`'s `need`) and B's turn grows its
  state into what is left, so after it the 111 GiB budget is full: 108 GiB
  of it idle cache (A's resident 83.6 of 90.3 GiB of DeepSeek's
  weights, or 13.7 of 21.0 GiB of Bolt's, B's whole closure, both models'
  state and plans). What A's return needs (the what-if: 6.6–7.4 GiB of
  weights read and 0.25 GiB (Bolt) or 0.81 GiB (DeepSeek) of state restored)
  is 21–1,500x the free room.
- **What those bytes cost today:** A's return reads 7.4–7.6 GiB at
  11.8–12.4 GiB/s (its swap's `restore` + `page-in`, 0.60–0.62 s), so the
  whole return's reading would fit in 6% of a 10 s gap. The free room's
  share of it is 0.000–0.028 s of A's 1.14–3.04 s time to first token.
- **Decision (the bound above):** the gain bound is below 1.05 in all 12
  cycles; at its best (bolt-ds, one cycle with 0.35 GiB free) it is 1.025.
  A spare-headroom warm-back cannot clear rule 11 on this pair, however it
  is built, so none is.
- **What would win is forbidden.** Warming all of A's displaced bytes would
  take 1.26–2.12x off A's return, but only by evicting B's cache in the gap,
  which D-007 and the plan's lead forbid. It would also be a guess about the
  next model: a tool call returns its result to the model that made it, so
  an agent's request after B's `tool_calls` is usually B's again, and the
  node, client-agnostic, cannot tell which comes. Choosing to trade B's
  cache for A's on a guess is a policy change beyond D-007 for the owner,
  not a warm-back.

### Other observations

- **The first return per server sets up for a second.** In ds-bolt the
  first cycle's return swap spent 0.97–1.31 s in `setup` (prewarming A's
  plans and graphs for the continuation's shape), the second 0.03–0.07 s;
  that is why A's TTFT ranges 1.6–3.0 s there. In bolt-ds the second
  cycle's switch to B (DeepSeek) took 2.03–2.10 s against 0.68–0.70 s in
  the first, the same way round. Compute, not bytes: no warm-back of
  extents touches it. Not isolated here.
- **Server start** took 12–14 s to ready (models load at first use).
