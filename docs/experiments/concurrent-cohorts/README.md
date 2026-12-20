<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Concurrent cohorts against time-slicing (M6 P4b)

Status (M6 P4c, 2026-12-18): cross-model overlap (decoding lanes' steps in
flight together, [below](#overlapped-lanes-against-time-slicing-m6-p4c))
beat time-slicing on wall at C1/C2/C4 on three GB10 pairs (1.026-1.071x,
separated ranges) and not on two Llama 3.2 1B artifacts; on the reviewed
final tree Command R7B + Phi-3.5 still qualifies at every C and the other
pairs at one C each (a slow first overlapped block, below); it stays an
off-by-default arm until a measured policy, cross-lane prefill order and
its workspace memory are settled. P4b1's interleaving and P4b2's
drain-less arm lost to time-slicing; the switch skip stays off by default.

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

## Overlapped lanes against time-slicing (M6 P4c)

What changed from P4b2's arm: the lanes' units really run together. P4b2
relied on a pipelined decode step left in flight at a lane change, and none
was (F48: history speculation keeps serving decode off the pipelined path,
[RE-129](../../rough-edges.md)). P4c does not depend on it. When two or more
lanes decode (`scheduler::ChooseLanes`), `NodeBackend::Advance` runs the lane
with the longest expected unit first, with a step hook
(`PagedNode::ScopedStepOverlap`). Once that unit's first device step is
queued on its model's stream, and before the driver waits for it, the hook
runs the next lane's unit: its step is queued on the other model's stream,
over that model's workspace, while the first is in flight. While the first
step's fence is still pending (`PagedNode::OverlappedStepDone`, a query
without a wait), the hook keeps selecting and running the other lanes'
next decode units, so a fast model is not held to a slow one's step rate.
Speculative verify units overlap like plain ones. A prefill unit runs alone
in its rotation turn, and a prefill left out of an overlapped unit runs
next (`scheduler::LaneChoice::next`), so a lane waiting to prefill is not
starved. (As first built, the rotation went on after the last overlapped
lane in lane order, which with three lanes, a prefill between two decoding
ones, came back to the first decoding lane and overlapped them again for as
long as both decoded; found in review.) While lanes overlap, their
models' host-timed samples are dropped (calibration, prefill telemetry, and
the speed policy's steady waves), since those host times include the other
model's work. `PagedNode::concurrent_steps` counts the steps queued while
another lane's step was still on the device (its fence pending), and
`NodeBackend::overlapped_units` counts the units that queued one; a nested
unit that only drained output, or began after the outer step had finished,
counts in neither (the runs below counted every hook entry; the final
tree's confirmation run counts this way). A completion reports
`"concurrent":true` only when its own unit ran so, and each lane's hang
recovery is its own (a nested lane's cancelled wait is never the outer
lane's; `ConcurrentServingGpu.BothLanesHungInOneOverlappedUnitAreEachRecovered`
stalls both lanes' steps in one overlapped unit through the test-only
`ServingOptions::diagnostic_hold_steps`, which reads a step's fence as
pending while it is set).

**Method.** `OverlapTiming.TimingOverlappedAgainstTimeSliced` (label
`timing`, one exclusive `--gpu` job per Spark, every pair's arms in it).
Pairs, each model with 4 request slots and a 4,096-token context:

- `spark-b`: Qwen2.5 0.5B FP16 + EXL3 4.0 (`qwen2-fp16` + `qwen2-exl3-4.0`),
  Llama 3.2 1B Q8_0 + Q4_K_M (`llama32-1b-q8_0` + `llama32-1b-q4_k_m`),
  Command R7B + Phi-3.5 mini Q8_0 (`commandr7b-q8_0` + `phi35-q8_0`).
- `spark`: Llama 3.2 1B Q4_K_M beside the Gemma 4 26B-A4B NVFP4 MoE
  (`llama32-1b-q4_k_m` + `gemma-4-26b-a4b-nvfp4`): small dense GGUF beside
  a large NVFP4 MoE.

Per pair, one discarded warm-up block (the first server a process starts
runs slow in either arm, P4b1 and P4b2), then 8 blocks ABBA (overlapped,
sliced, sliced, overlapped, ...), n = 4 per arm. Each block starts a server
in its arm, makes both models active and warms their plans (two solo
requests each), then for C = 1, 2, 4 starts C requests of each model
together (A's first; ~580 prompt tokens each, distinct per request, greedy,
the default configuration with history speculation on, asked to count to
400 so each decodes to its 128-token bound). Per cell: the wall time of all
the work, the mean time to first output (prefill), the decode rate (tokens
after each request's first, summed, over the span from the first output to
the last completion), each model's mean completion, and the overlapped units
and pipelined steps that ran.

**Bounds (written before the run, D-079, rule 11).** Per pair and C, the
ratios time-sliced / overlapped (wall; above 1 overlap is faster) and
overlapped / time-sliced (decode rate) on the paired blocks,
`tools/parity_gate.py --equiv-bound 0.01`:

- Overlap qualifies in a cell only if its wall ratio is classified `faster`
  with a geometric mean `>= 1.05x`, or `faster` with every overlapped block
  quicker than every time-sliced one (non-overlapping ranges, n = 4), and its
  decode-rate ratio is `faster` or `parity` (no decode regression hidden in
  the wall). The prefill phase (time to first output) is reported: the later
  model's requests no longer wait for the earlier cohort's end, so it is
  expected to fall without that being a throughput gain.
- An overlapped cell whose `overlapped_units` is 0 measured nothing: its
  verdict is void, not a loss.
- Where cells qualify, the policy overlaps there, bounded by the measured
  crossover (what separates the cells that win from those that do not), and
  time-slices elsewhere. Where none does, overlap does not win anywhere
  measured: the lanes are removed again and time-slicing stays the one
  behaviour between co-resident models.

**Runs** (2026-12-18, GB10, the bounds above unchanged across them). Two
earlier versions of the driver ran first, and each showed a loss the final
one fixes:

1. Lockstep (one unit of each lane per driver step, prefills overlapped;
   `spark`, the Llama + Gemma pair). Wall: 1.085x unresolved at C1 (one
   outlying block), 1.036x and 1.053x `faster` at C2 and C4. But the 1B
   model ran at the 26B model's step rate (its C4 requests finished at
   2.50 s against 0.49 s time-sliced), and TTFT was `slower` at C2 and C4
   (0.856x, 0.894x).
2. The fast lane goes on while the slow lane's step is in flight
   (prefills still overlapped; same pair). Wall `faster` at every C with
   separated ranges (1.067x [1.058, 1.076], 1.057x [1.033, 1.082], 1.065x
   [1.055, 1.074]), but TTFT `slower` at C1 (0.879x [0.855, 0.904]): two
   compute-bound prefills side by side each finish later.
3. Final: only decoding lanes overlap; a prefill runs alone in its turn.

Final version, time-sliced / overlapped (wall, TTFT) and overlapped /
time-sliced (decode rate), n = 4 paired blocks per cell unless noted,
`tools/parity_gate.py --equiv-bound 0.01`; "separated" means every
overlapped block was quicker than every time-sliced one:

| Pair | C | n | Wall | Separated | Decode rate | TTFT |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5 0.5B FP16 + EXL3 4.0 (spark-b) | C1 | 4 | 1.027x [1.007, 1.047] faster | yes | 1.308x [1.278, 1.338] faster | 1.063x [1.043, 1.083] faster |
| Qwen2.5 0.5B FP16 + EXL3 4.0 (spark-b) | C2 | 4 | 1.029x [1.008, 1.050] faster | yes | 1.063x [1.043, 1.084] faster | 1.495x [1.461, 1.530] faster |
| Qwen2.5 0.5B FP16 + EXL3 4.0 (spark-b) | C4 | 4 | 1.037x [1.035, 1.038] faster | yes | 1.055x [1.051, 1.058] faster | 1.379x [1.365, 1.393] faster |
| Command R7B + Phi-3.5 mini Q8_0 (spark-b) | C1 | 4 | 1.071x [1.067, 1.075] faster | yes | 1.294x [1.288, 1.300] faster | 1.513x [1.502, 1.525] faster |
| Command R7B + Phi-3.5 mini Q8_0 (spark-b) | C2 | 4 | 1.038x [1.034, 1.043] faster | yes | 1.114x [1.110, 1.119] faster | 1.808x [1.799, 1.818] faster |
| Command R7B + Phi-3.5 mini Q8_0 (spark-b) | C4 | 4 | 1.026x [1.022, 1.030] faster | yes | 1.058x [1.054, 1.062] faster | 1.930x [1.921, 1.940] faster |
| Llama 3.2 1B Q8_0 + Q4_K_M (spark-b) | C1 | 12 | 0.991x [0.947, 1.037] unresolved | no | 1.130x [1.070, 1.194] faster | 1.715x [1.643, 1.790] faster |
| Llama 3.2 1B Q8_0 + Q4_K_M (spark-b) | C2 | 12 | 1.005x [0.951, 1.061] unresolved | no | 1.128x [1.053, 1.208] faster | 1.468x [1.449, 1.488] faster |
| Llama 3.2 1B Q8_0 + Q4_K_M (spark-b) | C4 | 12 | 1.034x [1.015, 1.054] faster | no | 1.227x [1.205, 1.249] faster | 1.344x [1.293, 1.397] faster |
| Llama 3.2 1B Q4_K_M + Gemma 4 26B-A4B NVFP4 (spark) | C1 | 4 | 1.048x [1.032, 1.065] faster | yes | 1.291x [1.274, 1.309] faster | 0.872x [0.844, 0.902] slower |
| Llama 3.2 1B Q4_K_M + Gemma 4 26B-A4B NVFP4 (spark) | C2 | 4 | 1.039x [1.023, 1.056] faster | yes | 1.248x [1.228, 1.269] faster | 0.930x [0.898, 0.962] slower |
| Llama 3.2 1B Q4_K_M + Gemma 4 26B-A4B NVFP4 (spark) | C4 | 4 | 1.040x [1.022, 1.058] faster | yes | 1.264x [1.250, 1.277] faster | 0.928x [0.884, 0.974] slower |

**Verdict against the bounds.** Overlap qualifies at C1, C2 and C4 on three
pairs: Qwen2.5 FP16 + EXL3, Command R7B + Phi-3.5, and Llama 1B + Gemma 26B.
In every one of those cells the wall is `faster` with separated ranges and
the decode rate is `faster`. It does not qualify on the two Llama 3.2 1B
artifacts, re-run at n = 12 because n = 4 was noisy: C1 and C2 are
unresolved, and C4 is `faster` but its ranges are not separated. TTFT is
faster in every cell of the first three pairs above. On the Gemma pair it is
`slower` (0.87-0.93x): the lane rotation can put the 26B model's long prefill
ahead of the 1B model's short one, while the time-sliced arm runs the 1B
cohort first. Neither the crossover nor that ordering is resolved, so
`ServingOptions::overlapped_lanes` stays off by default and co-resident
models still time-slice. Before overlap becomes the default, three things
remain open: a measured policy that overlaps where it qualifies, shortest
prefill first across lanes, and the memory the per-model workspaces cost.

Every overlapped cell ran overlapped units (11 to 48 a block) and no
pipelined steps (history speculation, RE-129), so the gain is the
cross-model overlap itself. Mean completion over all requests rises with
overlap: time-slicing finishes the earlier model's cohort first and then
the other's, overlap finishes both near the end. For example, Command R7B +
Phi-3.5 at C4: 4.02 s against 3.56 s; Qwen2.5 FP16 + EXL3 at C4: 1.31 s
against 1.01 s. That is the throughput-first rule (rule 11: finish all the
work soonest), which the wall measures; per-request latency is not gated.

**Final tree (after review; same test, bounds and pairs, one exclusive job
per Spark, `m6-p4c-r2-time`, 2026-12-18, n = 4 per arm).** Review changed
the driver (a failed lane no longer starts the next, a prefill left out runs
next, per-lane hang recovery, probes not charged under overlap) and the
counters (`concurrent_steps` equal to `overlapped_units` in every block):

| Pair | C | Wall | Separated | Decode rate | TTFT |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5 FP16 + EXL3 | C1 | 1.030x [1.008, 1.052] faster | yes | 1.310x faster | 1.063x faster |
| Qwen2.5 FP16 + EXL3 | C2 | 0.993x [0.916, 1.076] unresolved | no | 1.024x unresolved | 1.450x faster |
| Qwen2.5 FP16 + EXL3 | C4 | 1.019x [0.975, 1.065] unresolved | no | 1.036x parity | 1.357x faster |
| Command R7B + Phi-3.5 | C1 | 1.058x [1.049, 1.067] faster | yes | 1.276x faster | 1.498x faster |
| Command R7B + Phi-3.5 | C2 | 1.019x [1.016, 1.023] faster | yes | 1.095x faster | 1.748x faster |
| Command R7B + Phi-3.5 | C4 | 1.026x [1.011, 1.041] faster | yes | 1.061x faster | 1.900x faster |
| Llama 1B Q8_0 + Q4_K_M | C1 | 1.067x [1.023, 1.112] faster | no | 1.227x faster | 1.789x faster |
| Llama 1B Q8_0 + Q4_K_M | C2 | 0.955x [0.702, 1.299] unresolved | no | 1.062x unresolved | 1.434x faster |
| Llama 1B Q8_0 + Q4_K_M | C4 | 1.011x [0.913, 1.120] unresolved | no | 1.217x faster | 1.296x faster |
| Llama 1B Q4_K_M + Gemma 26B NVFP4 | C1 | 1.048x [0.975, 1.127] parity | no | 1.309x faster | 0.897x slower |
| Llama 1B Q4_K_M + Gemma 26B NVFP4 | C2 | 1.038x [1.013, 1.064] faster | yes | 1.262x faster | 0.917x slower |
| Llama 1B Q4_K_M + Gemma 26B NVFP4 | C4 | 1.012x [0.962, 1.066] unresolved | no | 1.229x faster | 0.923x slower |

Command R7B + Phi-3.5 still qualifies at every C. The cells that no longer
resolve each have one slow overlapped block, and it is always block 1, the
first measured block after the single warm-up (which ABBA gives the
overlapped arm): Qwen C2 0.801 s against 0.718-0.731 s, C4 1.390 against
1.290-1.307; Llama C2 0.943 against 0.643-0.672; Gemma C1 0.947 against
0.867-0.875, C4 2.805 (109 overlapped units, against 35-37) against
2.533-2.576. In the other three overlapped blocks of each of those cells
every block is quicker than every time-sliced one. By the bounds as written
the verdict on the final tree is narrower than above (qualified: Command R7B
+ Phi-3.5 at C1/C2/C4, and one C on each other pair: Qwen C1 and Gemma C2
separated, the Llama pair's C1 at 1.067x), and the arm stays off by default
either way. A warm-up block per arm (or ABBA starting with the
control) before the next run of this test would separate the driver's
behaviour from the process's first blocks.

## Cross-lane order for overlapped lanes, and a default (M6 P4d)

What changed from P4c's arm (2026-12-18):

- **Cross-lane order** (`scheduler::ChooseLanes`). A lane that only
  delivers output already generated goes before another lane's prefill,
  and, across overlapping lanes, the shortest prefill goes first (its
  expected time at its model's calibrated prefill floor; a lane kept
  waiting past the starvation bound takes its turn before it). P4c's
  Gemma pair lost TTFT because the rotation ran the 26B model's prompt
  before the 1B model's first token was delivered and between its
  prompts. Every decoding lane overlaps, as in P4c.
- **A measured policy was built and dropped.** P4d first gated overlap by
  a measured gain: each lane's cost a token alone at its width against
  each overlapped unit's wall time, overlapping while the median gain was
  at least 1.05 and running the lanes apart below it, with probes (a lane
  run alone) to measure costs in the cohort. Six cost models (RE-151)
  never tracked the walls (gains read 0.5x to 3.4x of the walls'); its
  probes ran about as often as the lanes overlapped (42-87 probes against
  24-170 overlapped units a cell), each probe a unit-by-unit interleave
  that lost in P4b; decode gains fell against P4c's (Command R7B + Phi-3.5
  1.28/1.10/1.06x to 1.05/1.01/1.01x; Gemma pair 1.23-1.31x to
  1.02-1.05x), and on a re-run it overlapped the Llama 3.2 1B pair's C2 at
  an estimated 1.36 where the wall measured 0.888x (slower). Its TTFT
  gains came from the cross-lane order. The adversarial review's
  decision: drop it, land the order, time that.

**Method** (`OverlapTiming.TimingOverlappedAgainstTimeSliced`, P4c's
pairs and cells): overlapped lanes (P4c's overlap with the order above)
against time-slicing (lanes off). Each block restarts the server; per
pair four discarded warm-up blocks, two per arm (with one, P4c's and
P4d's first runs measured the overlapped arm's first block slow), then
12 blocks ABBA, n = 6 per arm. Each cell reports wall, mean TTFT over all
requests, each model's own mean TTFT, the decode rate, overlapped units
and concurrent steps; each block each model's workspace bytes
(activations and pool). One exclusive `--gpu` job per Spark: `spark-b`
runs Llama 1B Q8_0 + Q4_K_M, Command R7B + Phi-3.5 and Qwen2.5 FP16 +
EXL3, `spark` Llama 1B Q4_K_M + Gemma 26B NVFP4 (where each pair's
artifacts are).

**Bounds (written before the final run, 2026-12-18, D-079, D-142, rule
11).** Per pair and C, paired blocks, `tools/parity_gate.py --equiv-bound
0.01`, each phase on its own (no offsetting): wall, mean TTFT and each
model's own mean TTFT as time-sliced / overlapped, decode rate as
overlapped / time-sliced (above 1 overlap is faster).

- Overlap can become the default only if no cell has a `slower` phase:
  wall, decode rate, mean TTFT, or either model's own TTFT (a model whose
  requests wait longer for their first token because the other model's
  are served sooner is a loss, not offset by the mean). A cell
  `unresolved` on any of these is re-run once (its pair's job again);
  still unresolved, it does not pass.
- Every cell (all overlap whenever two lanes decode) must show the
  speed-only win of rule 11: wall `faster` with a geometric mean of at
  least 1.05x, or `faster` with separated ranges (n = 6 per arm).
- Memory: a co-resident pair maps both models' workspaces where
  time-slicing maps the larger shared one; the extra bytes per pair (the
  smaller model's workspace) are reported with the results.
- The owner decides the default from the outcome; any cell that fails
  keeps it off and is named with its cause.

**Results** (GB10, `spark-native` narrowed to sm_121, base `c8a2627cb`;
per pair and C, n = 6 paired blocks; ratio [95% CI] class, "sep" when
the arms' ranges do not overlap; above 1 overlap is faster). TTFT A is
the first model's (its requests arrive first), TTFT B the second's.

| Pair | C | Wall | Mean TTFT | TTFT A | TTFT B | Decode rate |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5 0.5B FP16 + EXL3 4.0 | 1 | 1.024 [1.016, 1.033] faster, sep | 1.457 faster, sep | **0.887 [0.859, 0.916] slower** | 1.607 faster, sep | 1.037 faster, sep |
| | 2 | 1.032 [1.020, 1.044] faster, sep | 1.399 faster, sep | **0.475 [0.459, 0.492] slower** | 1.777 faster, sep | 1.040 faster, sep |
| | 4 | 1.039 [1.030, 1.047] faster, sep | 1.457 faster, sep | **0.664 [0.644, 0.686] slower** | 1.769 faster, sep | 1.070 faster, sep |
| Command R7B + Phi-3.5 Q8_0 | 1 | 1.061 [1.034, 1.090] faster, sep | 1.625 faster, sep | **0.984 [0.972, 0.995] slower** | 1.916 faster, sep | 1.079 faster, sep |
| | 2 | 1.018 [1.016, 1.021] faster, sep | 1.597 faster, sep | **0.981 [0.970, 0.991] slower** | 1.813 faster, sep | 1.023 faster, sep |
| | 4 | 1.014 [1.009, 1.020] faster, sep | 1.565 faster, sep | **0.991 [0.982, 0.999] slower** | 1.744 faster, sep | 1.017 faster, sep |
| Llama 3.2 1B Q8_0 + Q4_K_M | 1 | 1.016 [0.949, 1.087] unresolved | 2.101 faster, sep | **0.899 [0.862, 0.936] slower** | 2.688 faster, sep | 1.033 unresolved |
| | 2 | 0.964 [0.901, 1.031] unresolved | 1.549 faster, sep | **0.783 [0.761, 0.806] slower** | 1.868 faster, sep | 0.993 unresolved |
| | 4 | 1.061 [1.037, 1.084] faster | 1.321 faster, sep | **0.656 [0.626, 0.688] slower** | 1.734 faster, sep | 1.198 faster, sep |
| Llama 3.2 1B Q4_K_M + Gemma 4 26B A4B NVFP4 | 1 | 1.069 [1.056, 1.083] faster, sep | 1.342 faster, sep | **0.882 [0.844, 0.922] slower** | 1.418 faster, sep | 1.079 faster, sep |
| | 2 | 1.032 [1.019, 1.046] faster | 1.225 faster, sep | **0.910 [0.855, 0.969] slower** | 1.258 faster, sep | 1.037 faster, sep |
| | 4 | 1.031 [1.010, 1.053] faster | 1.212 faster, sep | **0.758 [0.688, 0.836] slower** | 1.325 faster, sep | 1.056 faster, sep |

Overlapped units per cell (block means): 6-39, one concurrent step each;
`pipelined_hits` 0 in both arms. Memory: overlap maps the smaller
model's workspace beside the larger one's. The harness reports each
model's raw requirement (activations plus pool), not the mapped footprint
difference between the arms (the shared workspace is sized from maxima
and regions round up to extents): the smaller model's raw requirement is
296 MiB (Qwen2.5 EXL3), 652 MiB (Command R7B), 310 MiB (Llama 1B, both
pairs).

**The Llama 1B pair's re-run** (its job again): C1 wall 1.000 [0.930,
1.076] and C2 0.989 [0.941, 1.040] still `unresolved` (decode 1.013 and
1.020 unresolved), C4 1.068 [1.042, 1.095] faster with separated ranges
(decode 1.198, separated); TTFT A 0.92/0.79/0.68x `slower` again.

**Why the first model's TTFT is later.** Time-slicing runs the first
model's cohort (its requests arrive first) through all its prompts before
the second model runs; with lanes, the second model's prompts are
admitted at once and, shortest first across lanes, run between the first
model's (Qwen FP16 A against EXL3 B at C2: B's 0.5B EXL3 prompts are the
shorter, so A's second prompt waits for them and for the overlapped
decode units between, 0.115 s against 0.053 s). Mean TTFT gains 1.21-2.10x
because B's requests no longer wait for A's whole cohort: the order trades
A's first tokens for B's. It is the order the bounds now name as a loss
(each model's own TTFT).

**Why the Llama 1B pair's C2 does not win.** Its cells are 0.4-0.6 s,
19 overlapped units of two tiny models' decode steps (512 tokens), and
the decode rate is level (939 against 943 tokens/s, 0.993x unresolved):
both models' steps are short and launch- and host-bound, so the second
lane's step in flight beside the first adds little, while the overlapped
arm's walls spread (0.556-0.666 s against 0.570-0.598 s). At C4 the
batch makes each step long enough to hide the other's (decode 1.198x,
separated). Not profiled per kernel in this slice (P4e).

**Outcome (by the bounds above): the default stays off.** Every cell
fails the first bound: the first model's own TTFT is `slower` in all 12
(0.475-0.991x), and the Llama 1B pair's C1/C2 stayed `unresolved` on
their re-run. The second bound also fails there and in the Gemma pair's C2/C4 (wall
`faster` below 1.05x without separated ranges). Overlap's wall (1.014-
1.069x faster with separated ranges on Qwen, Command R7B and Gemma C1)
and decode wins stand; what P4e has to settle is the cross-lane order:
an order that keeps the first model's TTFT level (its admitted prompts
before another lane's) and still serves the second model's prompts
sooner, then this run again.

## An order that keeps the first model's TTFT (M6 P4e)

What changed from P4d's arm (2026-12-19):

- **Prompts before decode steps, oldest first, across lanes**
  (`scheduler::ChooseLanes`). The order across lanes is now the order
  within one cohort (`NextCohortUnit`) with lanes in place of members:
  while any lane's unit is a prefill, one prefill runs alone, the lane
  whose oldest waiting prompt was admitted first (then the shortest);
  a lane that only delivers output goes before it; with no prefill, every
  decoding lane runs in one overlapped unit. So the first-arriving
  model's prompts all run before a later model's, as time-slicing runs
  them, and the later model's prompts run before the first model's
  decode, not after its whole cohort. P4d's shortest prefill first ran
  the later model's shorter prompts, and overlapped decode units, between
  the first model's prompts (its TTFT 0.48-0.99x).
- **A later model's request is admitted after the earlier prompts.**
  While another model's lane has a prompt still to run, a request for a
  different model waits in the route's queue (`NodeBackend::Start`
  defers it, as time-slicing defers it for the whole cohort): admitted at
  once, its rendering and its lane's formation ran on the driver before
  the earlier model's first prompt (the first run below), and its prompt
  runs after those anyway. Its wait in the queue is its own (kept with
  the queued request, in the calibrated unit time below): held for the
  starvation bound, it is admitted with that wait (added in review, after
  the runs: the timing cells never reach the bound).
- **Aging in calibrated unit time, per request.** Each member keeps the
  cohort's accounting (`ScheduledMember::waited_seconds`: each unit that
  runs without it adds the longer of its measured time and its rows at
  the model's `recompute_ms_per_token`; its own unit sets it back to
  none), and another lane's unit adds to it as its own peers' do (an
  activation adds its measured time to the lanes left out). A lane's age
  is its runnable members' longest; past the starvation bound (60 s,
  D-102) it runs next (a prefill alone, a decode step overlapped with the
  other decoding lanes), so the bound holds per request across lanes.
  P4d aged a lane by wall time since it last ran, which counted a pause
  or a media wait as waiting (reworked in review: the timing runs below
  used a per-lane count, which no cell came near the bound of).

**Method.** P4d's (`OverlapTiming.TimingOverlappedAgainstTimeSliced`,
the four pairs, two warm-up blocks per arm, 12 blocks ABBA, n = 6 per arm;
`spark-b` the Llama 1B, Command R7B and Qwen2.5 pairs, `spark` the Gemma
pair); each cell now also prints its window on the system clock, so an
nsys trace of the same test is cut by cell.

**Bounds (written before the run, 2026-12-19, D-079, D-142, rule 11):
P4d's, unchanged.** Per pair and C, paired blocks, `tools/parity_gate.py
--equiv-bound 0.01`, each phase on its own (no offsetting): wall, mean
TTFT and each model's own mean TTFT as time-sliced / overlapped, decode
rate as overlapped / time-sliced (above 1 overlap is faster).

- Overlap can become the default only if no cell has a `slower` phase:
  wall, decode rate, mean TTFT, or either model's own TTFT. A cell
  `unresolved` on any of these is re-run once (its pair's job again);
  still unresolved, it does not pass.
- Every cell must show the speed-only win of rule 11: wall `faster` with
  a geometric mean of at least 1.05x, or `faster` with separated ranges
  (n = 6 per arm).
- Memory: the smaller model's workspace beside the larger one's, reported.
- Any cell that fails keeps the default off and is named with its cause.

**First run (the order alone, before the admission deferral;
`m6-p4e-time1`, `spark`, the Gemma pair).** Wall 1.042/1.031/1.037x
faster with separated ranges at C1/C2/C4 and the second model's TTFT
1.32-1.42x, but the first model's own TTFT still `slower`: 0.859x
[0.809, 0.911], 0.933x, 0.939x (about 6 ms at C1). The later model's
requests were admitted at once, so its lane formed, and a lane's
activation (a swap unit) runs before any prefill: it ran ahead of the
first model's prompt (RE-157). Admission's own host time measured 0.8-2.3
ms a cell in the runs below. Hence the deferral above; the tree below is
the final one.

**Results** (GB10, `spark-native` narrowed to sm_121, base `f9b16a389`;
per pair and C, n = 6 paired blocks, run 1 then the re-run the bounds
call for; ratio [95% CI] class, "sep" when the arms' ranges do not
overlap; above 1 overlap is faster). TTFT A is the first model's own,
TTFT B the second's. Jobs: `m6-p4e-time2`/`-time3` on `spark` (Gemma
pair) and on `spark-b` (the others).

| Pair | C | Run | Wall | Mean TTFT | TTFT A | TTFT B | Decode rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5 0.5B FP16 + EXL3 4.0 | 1 | 1 | 1.031 [1.019, 1.044] faster, sep | 1.567 sep | 0.989 [0.929, 1.053] unresolved | 1.713 sep | 1.035 sep |
| | | 2 | 1.023 [1.014, 1.033] faster, sep | 1.559 sep | **1.001 [0.950, 1.056] unresolved** | 1.698 sep | 1.025 sep |
| | 2 | 1 | **1.025 [0.999, 1.052] parity** | 1.655 sep | 1.051 [1.038, 1.064] faster | 1.764 sep | 1.022 parity |
| | | 2 | **1.015 [0.989, 1.042] parity** | 1.635 sep | 1.022 unresolved | 1.747 sep | 1.014 parity |
| | 4 | 1 | 1.050 [1.046, 1.055] faster, sep | 1.712 sep | 1.233 faster, sep | 1.813 sep | 1.034 sep |
| Command R7B + Phi-3.5 Q8_0 | 1 | 1 | 1.060 [1.053, 1.066] faster, sep | 1.891 sep | 0.998 [0.991, 1.005] parity | 2.391 sep | 1.074 sep |
| | | 2 | 1.058 faster, sep | 1.887 sep | 0.996 [0.981, 1.010] unresolved | 2.385 sep | 1.073 sep |
| | 2 | 1 | 1.030 [1.025, 1.036] faster, sep | 1.988 sep | 1.011 [1.000, 1.022] faster | 2.445 sep | 1.032 sep |
| | 4 | 1 | 1.028 [1.021, 1.035] faster, sep | 1.952 sep | 1.005 [0.983, 1.028] unresolved | 2.342 sep | 1.028 sep |
| | | 2 | 1.032 [1.027, 1.036] faster, sep | 1.961 sep | 1.017 [1.008, 1.026] faster, sep | 2.350 sep | 1.031 sep |
| Llama 3.2 1B Q8_0 + Q4_K_M | 1 | 1 | 1.087 [1.048, 1.128] faster | 2.397 sep | 1.000 [0.943, 1.062] unresolved | 3.167 sep | 1.101 faster |
| | | 2 | 1.075 [1.032, 1.121] faster | 2.438 sep | **1.012 [0.975, 1.050] unresolved** | 3.217 sep | 1.086 faster |
| | 2 | 1 | **1.014 [0.980, 1.049] unresolved** | 1.983 sep | 1.026 unresolved | 2.369 sep | 1.013 unresolved |
| | | 2 | **1.028 [0.995, 1.063] parity** | 1.978 sep | 1.016 [0.999, 1.033] parity | 2.369 sep | 1.029 parity |
| | 4 | 1 | 1.084 [1.062, 1.106] faster, sep | 1.823 sep | 1.169 faster, sep | 2.106 sep | 1.066 sep |
| Llama 3.2 1B Q4_K_M + Gemma 4 26B A4B NVFP4 | 1 | 1 | 1.048 [1.037, 1.059] faster, sep | 1.376 sep | 1.025 [0.934, 1.124] unresolved | 1.427 sep | 1.049 sep |
| | | 2 | 1.053 [1.043, 1.062] faster, sep | 1.370 sep | **0.966 [0.948, 0.985] slower** | 1.433 sep | 1.057 sep |
| | 2 | 1 | 1.037 [1.034, 1.041] faster, sep | 1.277 sep | 0.953 [0.806, 1.127] unresolved | 1.311 sep | 1.040 sep |
| | | 2 | 1.030 [1.019, 1.042] faster, sep | 1.276 sep | **0.982 [0.932, 1.034] unresolved** | 1.307 sep | 1.032 sep |
| | 4 | 1 | 1.041 [1.023, 1.059] faster, sep | 1.324 sep | 0.962 [0.886, 1.045] unresolved | 1.395 sep | 1.045 sep |
| | | 2 | 1.040 [1.034, 1.045] faster, sep | 1.308 sep | **0.977 [0.940, 1.015] unresolved** | 1.375 sep | 1.044 sep |

Every request completed in every block; overlapped units 6-37 a cell,
each with one concurrent step. Admission host time (`admit_s`) 0.8-2.3 ms
a cell in both arms.

**What changed against P4d.** The first model's own TTFT is level with
time-slicing in every cell: medians within 1-2 ms (Gemma C1 35.1 against
35.6 ms in run 1, 37.7 against 35.7 ms in run 2; P4d 0.48-0.99x, every
cell `slower`), and `faster` at C4 on the Qwen2.5 and Llama 1B pairs
(1.17-1.23x, the time-sliced arm's first-model prompts behind a
co-resident switch). The second model's TTFT is 1.31-3.22x faster (its
prompts run right after the first model's, not after its whole cohort),
mean TTFT 1.28-2.44x, wall and decode as P4d's.

**Outcome (by the bounds above): the default stays off.** Five cells pass
every bound: Command R7B + Phi-3.5 at C1, C2 (run 1) and C4 (resolved on
the re-run), and C4 on the Qwen2.5 and Llama 1B pairs. The others fail:

- **The first model's TTFT does not resolve at the 1% bound** (Qwen2.5
  C1, Llama 1B C1, Gemma C2/C4 unresolved twice; Gemma C1 `slower` on the
  re-run, 0.966x, about 1.5 ms). The medians are level, but a 35-65 ms
  phase varies 5-10% block to block in both arms, so six pairs cannot show
  it within 1%; and the Gemma pair's C1 still carries a small cost (its
  cause not found: the first model's lane activation against
  time-slicing's co-resident switch is the next candidate).
- **The two small pairs' C2 shows no speed-only win**: wall `parity`
  (Qwen2.5 1.025x and 1.015x; Llama 1B 1.014x unresolved, then 1.028x
  parity), decode level. Per kernel below.

**Per kernel: the Llama 1B pair (item 1).** The same test under nsys
(`--cuda-graph-trace=node`, `spark-b`, job `m6-p4e-time2` step 4), each
cell cut by its printed window; medians over the six blocks per arm
(nsys adds its own host time, so walls run above the table's).

| C | Arm | Wall ms | GPU busy ms | Both lanes' kernels at once ms | Kernel time summed ms | Graph instantiations (ms) | Graph exec destroys (ms) | Event polling ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | overlapped | 318 | 172 (54%) | 24.7 | 203 | 10 (18.6) | 0 | 25.3 |
| 1 | time-sliced | 344 | 181 (53%) | — | 188 | 10 (18.4) | 0 | 32.2 |
| 2 | overlapped | 559 | 313 (56%) | 52.7 | 380 | 9 (21.9) | 32 (10.7) | 47.0 |
| 2 | time-sliced | 572 | 315 (55%) | — | 326 | 8 (14.1) | 32 (11.0) | 46.7 |
| 4 | overlapped | 997 | 565 (57%) | 124 | 721 | 19.5 (23.0) | 57 (17.4) | 64.8 |
| 4 | time-sliced | 1093 | 583 (53%) | — | 614 | 31 (33.0) | 68.5 (21.4) | 66.7 |

- **Host-bound in both arms.** The GPU is idle 43-47% of every cell's
  wall: per decode step the driver's launch, graph instantiation and
  exec destroy, event polling and sampling leave gaps longer than the
  1B models' kernels. Overlap fills part of those gaps (both lanes'
  kernels at once 25/53/124 ms at C1/C2/C4).
- **Co-running kernels slow down,** so the GPU time overlap gains is
  partly spent: summed kernel time +8% at C1 and +17% at C2 and C4
  (`mul_mat_q` 68-70 against 62-64 us a launch, `stream_k_fixup` 5.5
  against 2.9 us, activation quantize 2.6 against 1.2 us; two small grids
  share SMs and L2). At C2 the union of busy time is level (313 against
  315 ms): the wall gains only the host gaps one lane's work hides behind
  the other's (13 ms, about 2%), hence `parity`. At C1 the concurrency is
  smaller but the slowdown too (+15 ms kernel, 9 ms less busy); at C4 the
  time-sliced arm also pays a co-resident switch's graph captures (31
  against 19.5 instantiations, 10 ms).
- **What it points to.** The gap is host time common to both arms:
  32-68 graph exec destroys a cell at C2/C4 (graphs dropped as the
  decode batch's composition changes, 11-21 ms) and 47-67 ms of event
  polling. Cutting those speeds up both arms; overlap's own gain on two
  small models is bounded by kernel contention, not launch overhead.

What is next: a first-model TTFT measurement that can resolve 1% (more
cells a block, or the TTFT of the first prompt alone), and a measured
crossover for overlap on two small models at C2 (where it gains under
3%), so overlap runs only where it wins (rule 11), not a modelled cost
(RE-151).

## Batched `SetAccess`, nsys gap attribution, and Gemma C1 (M6 P4f)

Fresh nsys traces on unmodified `dbc192985` (`m6-p4f-prof2` on `spark-b`,
Llama 3.2 1B pair; `m6-p4f-prof-gemma2` on `spark`, Llama 1B + Gemma 26B
pair) refined P4e's diagnosis:

| Pair | C | Arm | Wall ms | Busy ms | `gaps > 5 ms` | `gaps 0.02-5 ms` | Steady busy % |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Llama 1B | 1 | overlapped / sliced | 323.1 / 327.7 | 180.6 / 181.2 | 129.8 / 132.2 | 5.0 / 5.6 | 93.4 / 92.7 |
| Llama 1B | 2 | overlapped / sliced | 567.5 / 575.7 | 320.7 / 318.7 | 227.1 / 230.6 | 10.0 / 13.3 | 94.2 / 92.4 |
| Llama 1B | 4 | overlapped / sliced | 1015.9 / 1110.2 | 577.3 / 592.0 | 414.0 / 468.4 | 18.7 / 26.3 | 95.9 / 92.2 |
| Gemma | 1 | overlapped / sliced | 875.9 / 925.3 | 631.1 / 633.9 | 225.7 / 266.1 | 10.0 / 10.8 | 97.1 / 96.2 |
| Gemma | 2 | overlapped / sliced | 1650.8 / 1701.8 | 1078.0 / 1097.0 | 537.6 / 568.9 | 21.8 / 22.8 | 96.8 / 96.8 |
| Gemma | 4 | overlapped / sliced | 2722.7 / 2818.3 | 1931.2 / 1965.3 | 746.1 / 788.7 | 34.8 / 41.6 | 97.7 / 96.8 |

- **Steady-state decode is 92.2-97.7% GPU busy** (not per-step
  host-bound): `gaps 0.02-5 ms` are only 1.1-2.4% of wall.
- **`cuEventQuery` (46-68 ms) is 96-97% while the GPU is busy**
  (Llama C2: 44.0/46.1 ms time-sliced, 48.1/49.7 ms overlapped; only
  1.6-2.1 ms overlaps GPU idle). It still fires 119K-172K
  `cuEventQuery` + `cuCtxSetCurrent` calls/cell (`cuCtxSetCurrent`
  4.5-6.8 ms).
- **85-95% of GPU idle time is 8-10 `> 5 ms` stalls per cell:**
  1. `SlotLifecycle::MoveOffHeld` / `RebindPlansOf` on prefix reuse:
     `cuMemSetAccess` once per 2 MiB extent (128 calls / 8.9 ms Llama C2,
     256 calls / 18.8 ms Llama C4; 15.3 s across all paths incl. weight
     loads in the 16-block Gemma trace), `cudaGraphExecDestroy` (32 calls / 10.7 ms Llama C2,
     62-72 calls / 18.8-21.6 ms Llama C4, 100% in GPU idle gaps),
     `cuMemsetD8Async` (128-256 MiB), and `cudaMemcpyAsync` (43-86 MB).
  2. Non-CUDA CPU stalls (plan lowering / re-building after
     `MoveOffHeld` or shape transitions): 40.2 ms on Llama C2, 55-62 ms
     (×2) on Gemma C1, and 90.7 ms non-RT host before `first_k` on
     Gemma C4.
- **Gemma C1 `a_ttft` (P4e re-run 0.966x) appears driven by pre-kernel
  host variance (provisional pending P4g).** In `m6-p4f-prof-gemma2`,
  `overlapped` median `a_ttft` was 38.40 ms vs `time_sliced` 39.45 ms;
  GPU kernel busy time was identical (8.24-8.43 ms), while `first_k`
  swung 18.9-23.9 ms in both arms. Across `m6-p4f-abba-s2` (`n = 12` per
  arm), `base` C1 medians were 35.30 vs 35.40 ms, with +25 ms spikes
  (59.1–59.8 ms vs 34.2–36.9 ms) seen in `base` overlapped and candidate
  time-sliced before `b` is admitted; P4g will resolve whether any small
  overlap cost remains.

**What landed.** `CarryRegion`'s growing path (`src/scheduler/services.cc`)
now maps all extents first and calls `memory->SetAccess` once over the
contiguous range instead of once per 2 MiB extent (all-or-nothing rollback
via `UndoCarry` on known refusals; uncertain outcomes retain resources and
fail-stop as before). A second experiment deferring
`cudaGraphExecDestroy` from `RebindPlansOf` into `DirectStep`'s
`active_meanwhile` (keeping `retired_graph_bytes_` charged until drained)
was **reverted** (RE-159): it gained `1.012x` on Llama 1B C4
`time_sliced` (`1034.9 -> 1021.2 ms`, `a_ttft` `1.033x`), but regressed
Qwen2.5 C2/C4 (`0.989x` wall / `0.989x` decode at C2 `time_sliced`,
`+26-33 ms` / `0.985x` decode at C4).

**Bounds (written before the run, D-079, D-142, rule 11).** ABBA
(`base, setacc, setacc, base`, `n = 12` paired blocks per arm) via
`tools/parity_gate.py --equiv-bound 0.01`, separately on `time_sliced`
and `overlapped` for wall (`base / setacc`) and decode rate
(`setacc / base`): no cell `slower` on any phase.

**Results (`m6-p4f-iso` on `spark-b`, `m6-p4f-iso-s` on `spark`;
`tools/parity_gate.py --equiv-bound 0.01`, `n = 12` paired blocks per
arm, 0 `slower` cells across all 36):**

| Pair | C | Arm | Wall ratio [95% CI] | Status | Decode ratio | Status |
| --- | ---: | --- | --- | --- | ---: | --- |
| Qwen2.5 FP16 + EXL3 | 1 | time-sliced | 1.0100x [1.0023, 1.0177] | faster | 1.0095x | faster |
| Qwen2.5 FP16 + EXL3 | 2 | time-sliced | 1.0110x [1.0039, 1.0180] | faster | 1.0111x | faster |
| Qwen2.5 FP16 + EXL3 | 4 | time-sliced | 1.0028x [0.9852, 1.0207] | unresolved | 1.0028x | unresolved |
| Qwen2.5 FP16 + EXL3 | 1/2/4 | overlapped | 1.0041-1.0053x | parity | 1.0042-1.0053x | parity |
| Llama 3.2 1B Q8 + Q4 | 1/2/4 | time-sliced | 1.0010-1.0049x | parity | 1.0005-1.0070x | parity |
| Llama 3.2 1B Q8 + Q4 | 1/2/4 | overlapped | 0.9950-0.9971x | unresolved | 0.9947-0.9990x | parity (C2 unr.) |
| Llama 1B + Gemma 26B | 1/2/4 | time-sliced | 1.0009-1.0056x | parity | 0.9997-1.0048x | parity |
| Llama 1B + Gemma 26B | 1/2 | overlapped | 0.9969-0.9986x | parity | 0.9978-0.9992x | parity |
| Llama 1B + Gemma 26B | 4 | overlapped | 0.9953x [0.9881, 1.0027] | unresolved | 0.9951x | parity |

Overlapped vs time-sliced with `SetAccess`-only (`n = 12` paired blocks,
default still off): Qwen2.5 wall `1.025x sep / 1.019x / 1.048x sep`
(`a_ttft` C1 `0.990x` unresolved, C2 `1.037x` faster, C4 `1.240x` faster);
Llama 1B wall `1.073x / 1.004x unr. / 1.065x sep` (`a_ttft` C1 `0.981x`
unresolved, C2 `1.010x` parity, C4 `1.124x` faster); Gemma wall
`1.053x / 1.034x / 1.044x` all `faster sep` (`a_ttft` C1-C4
`0.980-1.004x` unresolved). Remainder moves to P4g (safe deferred
`cudaGraphExecDestroy`, plan-lowering stalls, `cuEventQuery` churn,
1%-resolving `a_ttft` metric, measured overlap crossover).

## Spin interval, lazy `RebindPlansOf`, fence-gated graph destroy, and warm `a_ttft` (M6 P4g)

Diagnostic probes on `6e1a21447` (`m6-p4g-diagrun-b` on `spark-b`,
`m6-p4g-diagrun-s` on `spark`, 4 blocks per pair) isolated all three
P4f findings:

- **`DirectStep` polling churn:** 5,650–8,768 `QueryStep` calls/step
  (`1.3–2.1 ms` CPU/step at `0.24 µs`/call) on Qwen2.5/Llama 1B and up
  to 10,320 calls/step (`2.72 ms` CPU/step) on Gemma 26B, spinning with
  zero delay inside `kSpinAhead = 1 ms` (`PauseSpin()` is a `yield` NOP
  on ARM64).
- **`RebindPlansOf`:** 80 calls / `282.85 ms` (`qwen2`: `157.2 ms`,
  571 plans rebound; `llama1b`: `125.6 ms`, 618 plans rebound) and
  20 calls / `91.47 ms` (`gemma`: 448 plans rebound), all with
  `erased=0`, `recl_p=0`, `recl_g=0`. Graphs dropped `38 -> 27 -> 3`
  (`llama1b`) and `31 -> 22 -> 4` (`qwen2`) strictly from `MoveOffHeld`.
  `rebind_seconds` was `20–36 ms` from eagerly calling
  `Ensure`+`TakeTensors`+`BindPrepared` on every cached plan, thrashing
  the single `SharedProgram`.
- **40–111 ms non-CUDA CPU stalls:** every measured model (including
  Gemma 4 26B NVFP4) was `rebindable=1 routed=0`. The stalls were cold
  `phase=2` (`kVerify`) plan lowerings triggered on first use inside
  each `Restart()` block (`llama1b` `segs=4 rows=16`: `40.4 ms`;
  `qwen2`: `80–111 ms`; `gemma`: `58–80 ms`, `+426 ms` in `c=2` and
  `+393 ms` in `c=4`).

**What landed.** Three shared-pipeline changes (no vendor types, no
model/arch gating):

1. **`kSpinQueryInterval = 5 µs`** (`paged_node_internal.h`,
   `paged_node_requests.cc`) inside the on-core spin window of
   `DirectStep` and `AwaitDirectJob` (capping queries to `<= ~200` per
   1 ms spin window); iteration 0 and every wake from sleep still query
   immediately.
2. **Lazy `RebindPlansOf`** (`plan_share.h`, `model_runner.*`,
   `batch_resources.cc`, `step_transaction.cc`): `RebindPlansOf` validates
   `Residues` and calls `Retable`, marking `SlotProgram::needs_rebind_`;
   `ModelRunner::FinishRebind` runs `Ensure` + `TakeTensors` +
   `BindPrepared`/`CheckPorts` only when a plan is next looked up in
   `Planned`, `Prewarm`, or `batch_resources.cc` (and `CaptureAhead`
   skips wrappers with `needs_rebind_`). A failed deferred rebind erases
   the entry via `PlanCache::EraseEntry` and falls back to re-lowering.
3. **Fence-gated deferred `cudaGraphExecDestroy` (fixes RE-159)**
   (`paged_node.{h,cc}`, `step_runs.h`, `plan_cache.h`, `model_runner.*`,
   `step_transaction.cc`): `RebindPlansOf` moves dead recordings via
   `StepPlanRuns::TakeGraphs` into `ModelRunner::retired_graphs_`,
   keeping their bytes charged until destroyed. `DirectStep` exposes
   `DirectStepPending()` during `meanwhile`, and `DrainRetiredGraphs(true)`
   destroys **one graph at a time only while the current step's GPU fence
   is pending** (stopping immediately on short Qwen2.5 steps instead of
   draining 36 graphs synchronously). `PlanCache::set_before_charge_refuse`
   drains retired graphs before refusing `ChargeGraph`; `ReclaimCandidates`
   remains read-only and offers retired graphs as `kGraph` candidates with
   `restore_seconds = 0` (reclaimed by `Reclaim`, which uncharges and
   credits their freed bytes); `DropPlans`, `Release`, and member
   destruction order (`plans_` → `retired_graphs_` → `programs_`) drain
   them unconditionally. Multi-segment variant charges attach to the
   first-pushed (last-popped) segment.

**Bounds (written before the run, D-079, D-142, rule 11).** Paired ABBA
(`base, cand, cand, base`, `n = 12` blocks per arm) via
`tools/parity_gate.py --equiv-bound 0.01`, separately on `time_sliced`
and `overlapped` for `wall_s`, `decode_tok_s`, and `a_ttft_s`. Warm
`TimingFirstModelTtft` (~2000-token unique unshared prompt, no
`Restart()` between repeats, `n = 12` paired repeats) with
`--equiv-bound 0.01`.

**Results — Cand vs Base (`m6-p4g-abba-b` on `spark-b`, `m6-p4g-abba-s2`
on `spark`, `n = 12`, `equiv-bound=0.01`):**

| Pair | C | Arm | Wall ratio | Status | `a_ttft` ratio | Status | `decode_tok_s` |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| Qwen2.5 FP16 + EXL3 | 1 | time-sliced | `1.0105x` | faster | `1.0070x` | parity | `1.0108x` faster |
| Qwen2.5 FP16 + EXL3 | 2 | time-sliced | `1.0102x` | faster | `1.0484x` | faster | `1.0106x` faster |
| Qwen2.5 FP16 + EXL3 | 4 | time-sliced | `1.0262x` | faster | `1.1379x` | faster | `1.0236x` faster |
| Qwen2.5 FP16 + EXL3 | 1 | overlapped | `1.0080x` | parity | `1.0209x` | unresolved | `1.0069x` parity |
| Qwen2.5 FP16 + EXL3 | 2 | overlapped | `1.0083x` | faster | `1.0443x` | faster | `1.0086x` faster |
| Qwen2.5 FP16 + EXL3 | 4 | overlapped | `1.0291x` | faster | `1.1637x` | faster | `1.0256x` faster |
| Llama 1B Q8 + Q4 | 2 | time-sliced | `1.0093x` | faster | `1.0782x` | faster | `0.9947x` unr. |
| Llama 1B Q8 + Q4 | 4 | time-sliced | `1.0115x` | faster | `1.0932x` | faster | `0.9936x` slower* |
| Llama 1B Q8 + Q4 | 2 | overlapped | `1.0086x` | parity | `1.0877x` | faster | `0.9926x` unr. |
| Llama 1B Q8 + Q4 | 4 | overlapped | `1.0011x` | parity | `1.0595x` | faster | `0.9863x` slower* |
| Command R7B + Phi-3.5 | 2 | time-sliced | `1.0037x` | faster | `1.0082x` | faster | `1.0032x` parity |
| Command R7B + Phi-3.5 | 4 | overlapped | `1.0044x` | parity | `0.9974x` | parity | `1.0046x` faster |
| Llama 1B + Gemma 26B | 2 | time-sliced | `0.9981x` | parity | `1.0835x` | faster | `0.9943x` unr. |
| Llama 1B + Gemma 26B | 4 | time-sliced | `1.0044x` | parity | `1.1274x` | faster | `0.9971x` parity |
| Llama 1B + Gemma 26B | 2 | overlapped | `1.0038x` | parity | `1.1170x` | faster | `0.9991x` parity |
| Llama 1B + Gemma 26B | 4 | overlapped | `1.0035x` | parity | `1.1439x` | faster | `0.9949x` unr. |

\* On Llama 1B C4, `a_ttft` dropped `-12.8 ms` (`time_sliced`, wall `-19.5 ms`)
and `-10.2 ms` (`overlapped`, wall `+0.7 ms`), shifting the
`after_first / (wall - first_output)` denominator (and on `overlapped`,
deferred destroys moved out of `a_ttft` drain after `first_output`);
`wall` is `1.0115x faster` (`time_sliced`) and `1.0011x parity`
(`overlapped`).

**RE-159 is resolved under the combined P4g change:** Qwen2.5 C2/C4 went
from `-1.1%` wall / `-1.5%` decode regressions in P4f to `1.008x–1.029x`
wall `faster`, `1.009x–1.026x` decode `faster`, and `1.044x–1.164x`
`a_ttft` `faster` (`-32.5/-34.8 ms` wall and `-12.2/-13.6 ms` `a_ttft`
at C4). The suspected cause of P4f's regression (burst-draining all
retired graphs past Qwen2.5's short step) was not separately isolated
from the other two P4g fixes in ABBA.

**Warm `TimingFirstModelTtft` on Gemma 26B + Llama 1B (`m6-p4g-abba-s2`,
`n = 12`, `equiv-bound=0.01`): `QUALIFIED`:**
- C1: `a_ttft_long` `1.0102x [0.9954, 1.0252]` `parity` (`106.35` vs `107.00 ms`); `b_ttft_long` `1.0541x faster`.
- C2: `a_ttft_long` `1.0049x [0.9975, 1.0124]` `parity` (`204.30` vs `205.65 ms`); `b_ttft_long` `1.0457x faster`.
- C4: `a_ttft_long` `1.0047x [0.9965, 1.0129]` `parity` (`406.35` vs `406.45 ms`); `b_ttft_long` `1.0322x faster`.
This confirms P4e's Gemma C1 `0.966x` was cold `first_k` host variance, not an overlap penalty.

**Overlap vs Time-sliced on Cand (`n = 12`, `equiv-bound=0.01`):**
- Command R7B + Phi-3.5: wall `1.0696x` / `1.0238x` / `1.0223x` (all `faster`, **SEP**); `b_ttft` `2.39x–2.50x`.
- Llama 1B + Gemma 26B: wall `1.0529x` / `1.0358x` / `1.0398x` (all `faster`, **SEP**); `b_ttft` `1.31x–1.44x`.
- Qwen2.5 FP16 + EXL3: wall `1.0273x` (**SEP**) / `1.0180x` (ovl) / `1.0376x` (**SEP**); `b_ttft` `1.72x–1.91x`.
- Llama 1B Q8 + Q4: wall `1.0752x` (ovl) / `1.0110x` `unresolved` (ovl) / `1.0449x` (ovl); `b_ttft` `2.13x–3.18x`.

**Decision:** `overlapped_lanes` stays **off by default** — Llama 1B C2
remains `1.011x [0.985, 1.038]` `unresolved` with overlapping ranges, and
`spark-b` `TimingFirstModelTtft` did not run before `m6-p4g-abba-b`'s
1800 s timeout (which completed all 144 `OverlapTiming` blocks). Large
pairs (Command R7B + Phi-3.5, Llama 1B + Gemma 26B) win cleanly at every
C with separated ranges; the measured crossover is small-model contention
at C2.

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
