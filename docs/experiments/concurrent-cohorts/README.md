<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Concurrent cohorts against time-slicing (M6 P4b)

Status (M6 P4b1, 2026-12-17): interleaving two active models' lanes failed
its throughput gate against time-slicing; lanes are an off-by-default
measurement arm, overlap on separate streams and its policy are P4b2.

## What is measured

Two models that fit together on `spark-b` (GB10): the published Qwen2.5 0.5B
FP16 and EXL3 4.0 bpw artifacts (`qwen2-fp16`, `qwen2-exl3-4.0`), each with
two request slots and a 4,096-token context. One server per block, in one arm:

- **concurrent** (`ServingOptions::interleaved_lanes`, each LLM on a
  workspace of its own): a request for the other active model joins the running
  work as a lane of its own; the lanes' units interleave, one model's
  completed unit then the other's (the previous lane's pipelined step drained
  first, so the GPU runs them in order).
- **time-sliced** (the default, P4a's behaviour):
  a request for the other model waits for the running model's cohort to end
  (run to completion, the default rule for requests of one class), then that
  model's cohort runs after a co-resident switch.

Each block makes both models active and warms their plans (two solo
requests each), then for C = 1 and C = 2 starts C requests of each model
together (A's first; ~580 prompt tokens each, distinct per request, greedy,
asked to count to 400 so each decodes to its 128-token bound; the case fails
below 90% of that) and the route's loop runs them to their ends
(`ConcurrentServingGpu.TimingConcurrentAgainstTimeSliced`, label `timing`,
one exclusive `--gpu` job). Per cell: all work's wall time, and each model's
mean completion time from the start. Eight blocks in ABBA order
(concurrent, sliced, sliced, concurrent, ...), four per arm.

## Bounds (written before the run, D-079)

- **Throughput (the gate).** Rule 11: finish all work soonest. The same
  work runs on one GPU either way, so concurrent's wall time must be at
  parity with time-slicing's: time-sliced / concurrent wall `>= 1.000x` on
  the means with the predeclared 1% bound (`tools/parity_gate.py
  --equiv-bound 0.01`, n = 4 per arm). A larger loss is a failed gate for
  interleaving, whose cost (a drain and a switch at every lane change) is
  then the thing to fix.
- **Latency (reported, not gated).** The later model's (B's) mean
  completion time: interleaving should bring it in; A's may move out by at
  most what B's units take.
- **Switch cost.** A co-resident switch to a model whose closure stayed
  resident skips the after-load checks and the prewarm (as measured here it
  also skipped the place check, which review restored: see Results);
  measured per block over 20 switches (10 each way) as the switch's
  `SwapParts::total`, and the work it skips (`AfterLoad`, `CheckPlaces`,
  `Prewarm` run right after it) timed alone (reported).

## Results

`spark-b` (GB10), one exclusive job (`p4b-tm2`, 2026-12-17), 8 blocks ABBA,
n = 4 per arm, every request decoding its 128 tokens (`generated` 256 at
C = 1, 512 at C = 2 in every cell). Seconds per block, in run order:

| Cell | Arm | Blocks | Mean |
| --- | --- | --- | ---: |
| C1 wall | concurrent | 1.351, 0.711, 0.737, 0.711 | 0.878 |
| C1 wall | time-sliced | 0.694, 0.709, 0.737, 0.732 | 0.718 |
| C2 wall | concurrent | 0.864, 0.779, 0.793, 0.841 | 0.819 |
| C2 wall | time-sliced | 0.762, 0.783, 0.824, 0.819 | 0.797 |
| C1 A done | concurrent / time-sliced | | 0.876 / 0.223 |
| C1 B done | concurrent / time-sliced | | 0.878 / 0.718 |
| C2 A done | concurrent / time-sliced | | 0.804 / 0.293 |
| C2 B done | concurrent / time-sliced | | 0.798 / 0.796 |

**Throughput gate: not qualified.** `tools/parity_gate.py --equiv-bound 0.01`
on the paired blocks (time-sliced / concurrent wall): C1 0.852x, 95% CI
[0.498, 1.459], one-sided lower bound 0.573x; C2 0.973x, [0.870, 1.088],
lower bound 0.895x; both unresolved, neither at parity. The first
concurrent block ran at half speed (1.35 s; a shared-host functional run
before it showed ~1.3 s in most concurrent C1 blocks), so interleaving's
cost varies with how each lane change's drain lines up with the other
lane's pipelined decode step; at best it ties time-slicing.

**Latency: no gain.** B's mean completion is unchanged (C2 0.798 vs
0.796 s) or later (C1 0.878 vs 0.718 s), and A's moves out by 3-4x
(0.22 -> 0.88 s): interleaving the same work only spreads each model's
completion over both models' time.

**Co-resident switch (first look).** Mean of the blocks' per-switch means
0.78 ms (median 0.74 ms, 20 switches a block, both ways); the checks the
first skip left out (after-load checks, places, prewarm) took 0.13 ms more
a switch when run after it. Review (2026-12-17) kept the place check in
the switch (cached on the scheduler's placement changes; an idle active
model's state can change places while another runs, and a moved place must
be caught before a kept graph replays it), so the skip was measured again
as it ships, below.

**Outcome.** By rule 11 (finish all work soonest; a speed-only feature runs
only where it wins) interleaved lanes stay a measurement arm
(`ServingOptions::interleaved_lanes`, off by default) and serving keeps
time-slicing between co-resident models. What can win is overlap: each
lane's step in flight on its own stream over its own workspace, so one
model's launch overhead hides under the other's kernels (P4b2), with a
policy that runs lanes only where they measure `>= 1.05x` time-slicing.

## The co-resident switch skip against P4a's full switch

What the skip is: a time-sliced switch to a co-resident model whose whole
closure stayed resident (nothing restored) leaves out its after-load
checks and its prewarm; its places are still checked. It is on by default
only if it qualifies under rule 11's paper-cut clause; otherwise P4a's full
switch stays the default (`ServingOptions::coresident_switch_skip`).

**Method.** `ConcurrentServingGpu.TimingCoResidentSwitchSkip` (label
`timing`, one exclusive `--gpu` job on `spark-b`), the two Qwen2.5 0.5B
artifacts above with time-slicing (the default), 8 blocks ABBA (skip,
full, full, skip, ...), n = 4 per arm, one server per block, both models
active and warm. Per block, three cells:

- `switch` (the skip's own part): 20 co-resident switches (10 each way, no
  request), each `SwapParts::total`; the block's mean.
- `warm` (end to end): 6 greedy requests of 8 tokens alternating the
  models, each beginning with its switch; the mean wall per request.
- `cold` (end to end): the same, after the incoming model's plans and
  graphs were dropped while it was idle (what the reclaim order takes of
  an idle model), so the rebuild the skip moves out of the switch (no
  prewarm) lands in the request's first units.

**Bounds (written before the run, D-079, rule 11).** Ratios full / skip
(latency: above 1 the skip is faster), `tools/parity_gate.py
--equiv-bound 0.01` on the paired blocks:

- `switch`: the geometric mean ratio `>= 1.05x` and the cell classified
  `faster` (its 95% CI above 1.000).
- `warm` and `cold`: each `faster` or `parity` (no end-to-end regression:
  95% one-sided lower bound `>= 0.990x` and CI high `>= 1.000`).
- All three hold: the skip stays on. Any misses: it is turned off by
  default (P4a's full switch), and stays only as the measurement arm.

**Results.** `spark-b` (GB10), one exclusive job (`p4brv-tm2`,
2026-12-17), 8 blocks ABBA, every request completed. Milliseconds per
block, in run order (skip, full, full, skip, skip, full, full, skip):

| Cell | Skip | Full (P4a) |
| --- | --- | --- |
| switch | 0.918, 0.764, 0.739, 0.766 | 0.909, 0.969, 1.720, 1.236 |
| warm request | 49.21, 33.58, 31.67, 33.69 | 34.79, 33.85, 34.17, 33.73 |
| cold request | 146.0, 234.4, 235.3, 234.7 | 768.2, 771.3, 782.4, 785.8 |

`tools/parity_gate.py --equiv-bound 0.01` (full / skip):

- `switch`: 1.474x, 95% CI [0.825, 2.631], one-sided lower bound 0.960x:
  unresolved, the bound needed `faster`.
- `warm`: 0.937x, [0.692, 1.268], lower bound 0.749x: unresolved, so no
  end-to-end parity either. The skip arm's first block (49.2 ms) carried
  it; the other three blocks were 31.7–33.7 ms against 33.7–34.8 ms.
- `cold`: 3.726x, [2.584, 5.374]: faster. The full switch's prewarm
  rebuilds the model's canonical shapes, ~0.54 s a switch here, where the
  request's own first units rebuild only what they use.

**Outcome: not qualified.** The switch cell and the warm end-to-end cell
missed their bounds, so by the rule written above the skip is off by
default (`coresident_switch_skip = false`: P4a's full switch) and stays as
the measurement arm. The cold cell is a separate finding for the switching
policy: the full switch's synchronous prewarm costs a switch back to a
model whose plans the reclaim order took far more than lazy rebuilding
does. A prewarm bounded to what the next request uses, or deferred, is
its own measured change (with enough blocks to resolve a sub-millisecond
switch cell), not this slice's.
