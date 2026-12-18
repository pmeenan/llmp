<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Concurrent cohorts against time-slicing (M6 P4b)

Status (M6 P4b2, 2026-12-18): neither interleaving two active models' lanes
(P4b1) nor overlapping them on separate streams (P4b2) beat time-slicing in
any cell on GB10; the lanes arm and its API were removed, co-resident
models time-slice, and the co-resident switch skip stays off by default.
The arms below are described as they ran; the code for them is gone.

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

## Overlapped lanes against time-slicing (M6 P4b2)

What changed from P4b1's arm: a lane change no longer drains the previous
lane's pipelined decode step (`Server::RunLane`). Each LLM already has its
own compute stream and (P4b1) its own workspace, cuBLAS handle and launch
context, so the step left in flight on one model's stream runs beside the
next lane's unit on the other's: at each lane change both streams hold a
queued step, and the GPU may run them together. Units that are not a
pipelined decode step (prefill waves, a step with stop strings, logprobs or
a prompt in its cohort) still run one at a time, as before.

**Method.** `ConcurrentServingGpu.TimingConcurrentAgainstTimeSliced`
(label `timing`, one exclusive `--gpu` job on `spark-b`), as P4b1's with
C = 4 added (each model 4 request slots) and a second, larger co-resident
pair already on the Spark: the Qwen2.5 0.5B pair above (FP16 + EXL3 4.0)
and Command R7B + Phi-3.5 mini (`commandr7b-q8_0` + `phi35-q8_0`, both
GGUF Q8_0, 8.0 + 3.8 GB). Per pair, 8 blocks ABBA (concurrent, sliced,
sliced, concurrent, ...), n = 4 per arm; per block, C = 1, 2, 4. Each cell
also prints each model's pipelined steps claimed in flight
(`ModelRunner::pipelined_hits`), so the concurrent arm's overlap is shown
to have run (its decode steps left in flight across lane changes).

**Bounds (written before the run, D-079, rule 11).** Per pair and C, the
throughput ratio time-sliced / concurrent wall on the paired blocks,
`tools/parity_gate.py --equiv-bound 0.01`:

- Lanes qualify in a cell only if it is classified `faster` (95% CI above
  1.000) with a geometric mean `>= 1.05x` (a speed-only feature runs only
  where it wins by 5%).
- Where some cells qualify, the lane policy picks lanes there by measured
  costs and time-slicing elsewhere (fake/CPU tests of the choice).
- Where no cell qualifies, overlap does not win anywhere measurable: the
  lanes arm and its dead code are removed, and time-slicing stays the one
  behaviour between co-resident models (the per-model workspaces and the
  switch skip stay).
- Latency (each model's mean completion) is reported, not gated.

**Addendum, a third pair (written before its run, after the first two).**
The first run (`p4b2-tm-1`) showed no pipelined step in either pair
(`pipelined_hits` 0 in every cell): the Qwen2.5, Command R7B and Phi-3.5
heads are padded past their tokenizers (`Llm::PaddedHead`), which keeps
their decode off the pipelined path, so their units stayed one at a time
and the concurrent arm could not overlap anything there. To measure overlap
where it can run, the same cells on a pair whose heads are not padded and
which pipelines its decode: Llama 3.2 1B Q8_0 + Q4_K_M
(`llama32-1b-q8_0` + `llama32-1b-q4_k_m`, already on `spark-b`), same
bounds, its own exclusive job.

**Results.** `spark-b` (GB10), 8 blocks ABBA per pair, n = 4 per arm,
every request decoding its 128 tokens (`generated` 256, 512, 1,024 at
C = 1, 2, 4 in every cell). The first two pairs ran in `p4b2-tm-1`, the
Llama pair in `p4b2-tm-2` (both 2026-12-18). Wall seconds per block, each
arm in run order; the ratio is time-sliced / concurrent wall
(`tools/parity_gate.py --equiv-bound 0.01`, above 1 overlap is faster):

| Pair | C | Concurrent (overlapped) | Time-sliced | Ratio [95% CI] | Status |
| --- | ---: | --- | --- | --- | --- |
| Qwen2.5 0.5B FP16 + EXL3 | 1 | 1.300, 0.715, 0.699, 0.700 | 0.705, 0.719, 0.706, 0.708 | 0.864x [0.527, 1.416] | unresolved |
| Qwen2.5 0.5B FP16 + EXL3 | 2 | 0.860, 0.776, 0.783, 0.780 | 0.817, 0.815, 0.799, 0.804 | 1.012x [0.944, 1.086] | unresolved |
| Qwen2.5 0.5B FP16 + EXL3 | 4 | 1.381, 1.397, 1.344, 1.342 | 1.381, 1.376, 1.371, 1.381 | 1.008x [0.977, 1.040] | unresolved |
| Command R7B + Phi-3.5 Q8_0 | 1 | 8.154, 1.440, 1.446, 1.531 | 1.437, 1.440, 1.444, 1.439 | 0.638x [0.163, 2.497] | unresolved |
| Command R7B + Phi-3.5 Q8_0 | 2 | 2.891, 2.368, 2.362, 2.397 | 2.344, 2.347, 2.341, 2.352 | 0.940x [0.803, 1.100] | unresolved |
| Command R7B + Phi-3.5 Q8_0 | 4 | 4.595, 4.507, 4.486, 4.505 | 4.470, 4.438, 4.465, 4.474 | 0.986x [0.970, 1.003] | unresolved |
| Llama 3.2 1B Q8_0 + Q4_K_M | 1 | 1.380, 0.448, 0.451, 0.459 | 0.476, 0.391, 0.440, 0.448 | 0.732x [0.328, 1.633] | unresolved |
| Llama 3.2 1B Q8_0 + Q4_K_M | 2 | 1.145, 0.687, 0.724, 0.738 | 0.805, 0.689, 0.703, 0.707 | 0.900x [0.692, 1.171] | unresolved |
| Llama 3.2 1B Q8_0 + Q4_K_M | 4 | 1.423, 1.193, 1.191, 1.188 | 1.294, 1.189, 1.214, 1.170 | 0.977x [0.902, 1.057] | unresolved |

Mean completion (seconds, A / B; concurrent then time-sliced): Qwen C1
0.85 / 0.85 vs 0.22 / 0.71, C4 1.35 / 1.36 vs 0.51 / 1.38; Command R7B +
Phi-3.5 C4 4.44 / 4.52 vs 2.38 / 4.46; Llama C4 1.13 / 1.22 vs 0.58 / 1.19.
Each run's first concurrent block (the first server its process starts)
is a cold-process outlier (1.3-8.2 s at C1); without it, the concurrent
arm is at best level with time-slicing and never ahead by more than 1.2%.

**No step overlapped.** `pipelined_hits` was 0 for both models in every
cell of all three pairs, the Llama pair included, so the addendum's
padded-head explanation was not the whole cause: in these cooperative
serving cohorts no decode step was left in flight at a lane change, and
without the drain `RunLane` ran exactly the units P4b1's interleaving ran.
Each unit the one driver thread runs is synchronous; overlap needs more
than one unit in flight per model (a driver that does not wait on a unit
before the other model's), which is an execution redesign, not a lane
policy. Why the pipelined decode step did not engage in these cohorts
(greedy, no stop strings or logprobs) is a separate finding, reported to
the serving work rather than chased here.

**Outcome (by the bounds above): no cell qualifies.** No cell is `faster`,
none reaches 1.05x. No overlap was actually exercised (no step in flight at
any lane change, above), so this verdict covers the arm that ran,
interleaving lanes without the drain, not true concurrent execution of two
models' units; that is P4c's (a driver that issues units without waiting
on each, after F48 finds why no decode step pipelined). By the rule written
before the run, the lanes
arm (`ServingOptions::interleaved_lanes`, `Server::BeginLane`..`OpenLane`,
`NodeBackend::Lane`, per-owner plan floors, the lanes' reclaim protection
and 503 refusal) and `"execution":{"concurrent":...}` were removed; a
request for another active model waits for the running cohort and
time-slices (P4a). Per-model workspaces stay as an internal option
(`ServingOptions::model_workspaces`, off by default: with time-slicing they
only cost memory), and the switch skip stays as its own arm (below).
Correctness under overlap (forks over shared state blocks, a lane that no
longer fits, a lane cancelled mid-cohort) is moot with the lanes gone; the
cancel and fork paths are the time-sliced ones the serving suites cover.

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

### The skip for the switching policy (M6 P4b2)

P4b1's run left the skip off: its switch cell (sub-millisecond, 20
switches a block) and its warm end-to-end cell were unresolved at n = 4,
while the cold cell measured the skip 3.73x faster (the full switch's
synchronous prewarm rebuilds the incoming model's canonical shapes, ~0.54 s,
where the request's own first units rebuild only what they use). What the
switching policy needs to know is whether a switch back after the reclaim
order took the incoming model's plans should rebuild lazily, without making
any other switch slower.

**Method.** The same test and cells, 16 blocks ABBA (n = 8 per arm), in
the same exclusive job as the lanes' run.

**Bounds (written before the run, D-079, rule 11's paper-cut clause).**
Ratios full / skip, `tools/parity_gate.py --equiv-bound 0.01`:

- `cold` (the skip's own part: the prewarm it leaves out): `faster`, with
  a geometric mean `>= 1.05x`.
- `warm` and `switch`: no regression: each `faster` or `parity`.
- All hold: the skip goes on by default (`coresident_switch_skip`), so a
  co-resident switch whose closure stayed resident rebuilds lazily. Any
  miss: it stays off, and the miss is reported.

**Results.** `spark-b` (GB10), in the lanes' exclusive job (`p4b2-tm-1`,
2026-12-18), 16 blocks ABBA, every request completed. Milliseconds per
block, each arm in run order:

| Cell | Skip (n = 8) | Full (P4a, n = 8) |
| --- | --- | --- |
| switch | 1.049, 0.796, 0.739, 0.769, 0.765, 0.785, 0.845, 0.825 | 0.889, 1.327, 0.930, 1.072, 1.071, 0.857, 0.855, 0.855 |
| warm request | 50.26, 33.50, 32.31, 33.15, 32.76, 33.31, 34.90, 34.31 | 33.57, 33.52, 33.38, 34.67, 33.31, 30.51, 31.03, 31.59 |
| cold request | 149.95, 244.18, 244.06, 248.28, 241.52, 247.75, 247.67, 248.03 | 803.75, 788.41, 799.71, 800.22, 792.46, 790.08, 777.85, 787.91 |

`tools/parity_gate.py --equiv-bound 0.01` (full / skip):

- `cold`: 3.428x, 95% CI [2.946, 3.989]: faster (its bound holds).
- `switch`: 1.189x, [0.990, 1.427]: parity (its bound holds).
- `warm`: 0.928x, [0.821, 1.049], one-sided lower bound 0.841x:
  unresolved (its bound misses). As in P4b1's run, the skip arm's first
  block (50.3 ms; the first server the process starts, which ABBA gives
  the skip arm) is an outlier, but the last two pairs also ran the skip
  slower (34.9 and 34.3 ms against 31.0 and 31.6 ms), so the cell is not
  shown at parity either way.

**Outcome: the skip stays off.** The warm cell missed its bound, so by the
rule written above `coresident_switch_skip` stays false (P4a's full switch)
and the arm stays for measurement. The cold finding stands at n = 8: a
switch back after the reclaim order took the incoming model's plans pays
the full switch's synchronous prewarm (~0.54 s here), 3.4x the lazy
rebuild's request. A switching-policy change that leaves out the prewarm
only when the incoming model's plans were taken (the cold case alone, a
warm switch unchanged) would be gated on the cold cell without touching
the warm one; it is reported for the switching-policy item, not taken
here. Every run's first block is a cold-process outlier in whichever arm
ABBA puts first; a discarded warm-up block would make later runs of these
tests cleaner.
