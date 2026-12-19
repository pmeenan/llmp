<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Swap pipelining and load order (M6 P5)

Status (M6 P5c, 2026-12-19): deferred prewarm is on by default (P5b2). P5c landed the
foundational per-layer swap machinery — (a) `PagedWeights` per-layer extent map, (b) first-use
group page-in ordering, (c) scheduler-published per-group completion with device-waitable
`GroupEvent`s (a fence where one covers the group, else completed once the group is
resident), (d) `Catalog::ExtendLease` + `Scheduler::HoldLoadingLease` + resident-only
step admission + early commit signal in `SwapProgram`, and (f) deterministic fake-backend
failure-after-commit testing. P5c2 carries (e) the layer-sliced `StepProgram` + `serving_swap.cc`
wiring + serving-level undo after commit, and (g) the ABBA measurement against P5's 1.13-1.57x
overlap bounds. Drafter-last loading stays P5b's.

## The question

plan.md's **Swap pipelining and load order** (owner, 2026-10-02): today an
activation that does not fit beside the active models is load-then-run
(`Server::Activate`: write-back and evictions, the incoming state restored,
its missing weight extents paged in, then its checks and prewarm, `setup`,
and only then the request's first unit). Would any of these take enough off
the time to first token after a swap to clear rule 11 (a speed-only feature
runs only where it is at least 1.05x the better baseline, or a smaller gain
shown by at least 3 runs per arm with non-overlapping ranges)?

- **overlap**: each layer runs once its extents are resident, so the first
  prefill unit overlaps the reads (graphs wait on per-layer load completion,
  or a layer-sliced `StepProgram` that M7's layer-major prefill can share);
- **load order**: page-in by first use (dense and attention weights and the
  restored state before later layers; a drafter after the first token);
- **setup**: the swap's checks, plans and graphs built beside the reads, or
  kept so a return does not rebuild them (W1 saw a model's first return per
  server spend about 1 s in `setup`).

## What is measured

[`tools/swap_ttft_bench.py`](../../../tools/swap_ttft_bench.py) (tests in
`tools/tests/test_swap_ttft_bench.py`). One server per shape and block,
defaults (partial eviction, retention on, priority-aware switching), context
16,384, 2 slots per model. Requests are greedy chat completions of at most 16
tokens; a trace capture (D-147) covers each server's measured sequence.

1. `first`: B loaded by a short request, then A's first request (an
   8,000-character prompt): A's whole closure read, its plans cold.
2. Both models warmed twice (short requests, A last).
3. For each A prompt length (2,000, 8,000 and 32,000 characters, about 0.45K,
   1.8K and 7.3K tokens): a turn on B (8,000 characters, it swaps B in), a new
   conversation on A (`new-<chars>`, A swapped back), another turn on B, then
   A's continuation with a 1,200-character tool result (`cont-<chars>`: its
   state restored, the cached prefix reused). B's turns are recorded as `b`.

Per request: its time to first token (`paged` span), its paging and
first-token compute (`breakdown` span), its swap's `evict`, `restore`,
`page-in` and `setup` parts and bytes read, its prefill units (the first
unit's rows and seconds), and the runtime log's prewarm lines.

The bounds, each the most a perfect implementation could take off TTFT
(TTFT / (TTFT − saving)):

| Bound | Saving |
| --- | --- |
| `overlap` | min(restore + page-in, the first prefill unit): only the first unit can run before every extent is in, and it can hide at most the reads |
| `setup_par` | min(setup, restore + page-in): the setup run beside the reads |
| `setup_gone` | the whole setup: plans and graphs kept or built off the path |
| drafter | a drafter's bytes at the swap's read rate (from the shape with and without the drafter attached) |

Load order without overlap changes nothing before the first token (every
extent is in before the first unit runs), except what it defers past it (a
drafter), so it is priced by the drafter bound and inside `overlap`.

### Shapes

Artifacts already imported (nothing staged or imported for this):

- `spark-b`: **`ds-bolt`** A DeepSeek V4 Flash 0731 UD-Q2_K_XL
  (`a7d4b845…`, 91 GB, MoE), B Nemotron 3.5 Bolt 74B-A9B (`34b5d1ed…`, 21 GB,
  MoE); **`dsd-bolt`** the same with DeepSeek's DSpark drafter
  (`ece99a8e…`, 11 GB) attached to A.
- `spark`: **`q38-g4`** A Qwen3.8 Flash Next ModelOpt NVFP4 (`3d39c092…`,
  97 GiB, MoE, MTP in the artifact), B Gemma 4 31B NVFP4 (`d3d1b825…`, 31 GB,
  dense); **`g4-q38`** the same pair with the dense model as A.

One `--gpu` job per Spark (page cache dropped before it), a narrowed
`-DLLMP_CUDA_ARCHITECTURES=121` build of main `999a6d8fb` with this harness;
a one-block, one-length probe first checks the harness end to end (its
numbers are not the result); then 3 blocks.

## Decision bound (written before the run, D-079)

- A candidate is **built** only where its bound is at least 1.05 in every run
  of a case (n = 3 per case and shape); a case below 1.05 in any run keeps
  the baseline there (the policy would pick it), and the candidate must be
  measured against the load-then-run swap after it is built (rule 11's ABBA,
  never slower in any case where it runs).
- **Nothing pays** if every candidate is below 1.05 in some run of every
  case of every shape: nothing is built, these numbers are recorded, and the
  plan item says so.
- The bounds are upper bounds (perfect overlap, free bookkeeping); a case
  that clears one is a lead, not a result.
- A request with a problem (no swap where one was expected, a dropped trace
  event, a failed request) is discarded and reported.

## The deferred prewarm: bounds (written before its A/B, D-079, rule 11)

The first run (`m6-p5-time-1`, below) put the setup on the path where the
reclaim order took the incoming model's plans and graphs: a swap's
synchronous prewarm rebuilt its canonical shapes (up to 1.5 s), where the
request's own units lower only what they use (P4b2 measured the same on a
co-resident switch: 3.7x). The arm `defer`
(`ServingOptions::deferred_prewarm`, `LLMP_DIAGNOSTIC_DEFERRED_PREWARM=1`)
ends a swap after its checks and runs the prewarm while the node is idle,
stopping between items at the first arrival; `sync` is today's.

- **Method.** `swap_ttft_bench.py run --arms sync,defer --blocks 4` (ABBA:
  sync, defer, defer, sync, ...; n = 4 paired blocks), one `--gpu` job per
  Spark: `spark` q38-g4 and g4-q38 (lengths 2,000 and 8,000), `spark-b`
  ds-bolt (2,000, 8,000 and 32,000). `swap_ttft_bench.py gate` builds
  `tools/parity_gate.py`'s payload: per shape and case, time to first
  token (required) and the request's wall time (cross-check), latency
  ratios sync / defer (above 1: defer faster), `--equiv-bound 0.01`.
- **Default on** only if no cell (TTFT or wall) is `slower` and at least
  one TTFT cell is `faster` with a geometric mean of at least 1.05x (rule
  11: it wins where it runs; a case where sync's setup is empty gives it
  nothing to move and must only not be slower).
- **Otherwise** it stays an off-by-default measurement arm, these numbers
  recorded.

## The deferred prewarm's re-gate (P5b): bounds (written before its run, D-079, rule 11)

After RE-155's fix (P5b1), with a finer stop: an item's lowering and its capture are
two steps, and the stop is asked between them, so a request that arrives during a
lowering does not also wait for its capture (`ModelRunner::PrewarmHotPlans`). Each
idle-time prewarm call is traced (`plans` track, `prewarm`), and the bench records each
request's `stall_s`: that call's end past the request's arrival (the stop latency).

- **Method.** As P5's A/B: `swap_ttft_bench.py run --arms sync,defer --blocks 4`
  (ABBA, n = 4 paired blocks), one `--gpu` job per Spark on a narrowed build of this
  slice: `spark` q38-g4 and g4-q38 (lengths 2,000 and 8,000), `spark-b` ds-bolt (2,000,
  8,000 and 32,000). `swap_ttft_bench.py gate`, then `parity_gate.py --equiv-bound
  0.01`, ratios sync / defer (above 1: defer faster).
- **Default on** only under P5's rule: no cell (TTFT or wall) `slower`, and at least one
  TTFT cell `faster` with a geometric mean of at least 1.05x; every shape measured, each
  cell with at least 3 paired blocks (a cell short of that, after discarded requests, is
  rerun, never read as a pass).
- **Otherwise** it stays an off-by-default measurement arm, these numbers recorded, with
  the stall distribution as the likely reason where a wall cell lost.

## Results

### Where the time goes (characterization)

Means over runs, seconds (`spark`: `m6-p5-time-1`, main `999a6d8fb`, n = 3, n = 2 for
q38-g4 after RE-155's refusal; `spark-b`: the `sync` arm of `m6-p5-time-2`, n = 4).
`reads` = restore + page-in; `unit` = the first prefill unit; bounds as above.

| Shape | Case | TTFT | reads | setup | unit | overlap | setup_gone |
| --- | --- | --- | --- | --- | --- | --- | --- |
| q38-g4 | first | 6.92 | 5.65 | 0.32 | 0.80 | 1.13 | 1.05 |
| q38-g4 | new-2000 | 2.64 | 0.42 | 1.46 | 0.40 | 1.18 | 2.24 |
| q38-g4 | new-8000 | 1.58 | 0.52 | 0.01 | 0.75 | 1.49 | 1.00 |
| q38-g4 | new-32000 | 2.88 | 0.51 | 0.09 | 1.93 | 1.22 | 1.03 |
| q38-g4 | cont-2000/8000/32000 | 1.17-1.26 | 0.51-0.53 | 0.01-0.02 | 0.32-0.33 | 1.35-1.37 | 1.00-1.02 |
| g4-q38 | first | 4.76 | 2.45 | 0.00 | 1.72 | 1.57 | 1.00 |
| g4-q38 | new-2000 | 1.24 | 0.30 | 0.00 | 0.60 | 1.31 | 1.00 |
| g4-q38 | new-8000 | 2.76 | 0.31 | 0.00 | 1.90 | 1.13 | 1.00 |
| g4-q38 | new-32000 | 7.46 | 0.38 | 0.17 | 3.99 | 1.05 | 1.02 |
| g4-q38 | cont-2000/8000/32000 | 1.37-2.09 | 0.30-0.53 | 0.11-0.36 | 0.42-0.44 | 1.25-1.29 | 1.06-1.21 |
| ds-bolt | first | 10.68 | 7.64 | 0.43 | 2.38 | 1.29 | 1.04 |
| ds-bolt | new-2000 | 1.88 | 0.64 | 0.01 | 1.00 | 1.51 | 1.00 |
| ds-bolt | new-8000 | 2.91 | 0.60 | 0.01 | 2.08 | 1.26 | 1.00 |
| ds-bolt | new-32000 | 7.59 | 0.60 | 0.26 | 6.44 | 1.09 | 1.04 |
| ds-bolt | cont-2000/8000/32000 | 3.71-4.41 | 0.63-0.65 | 1.88-2.52 | 0.78-0.83 | 1.17-1.20 | 2.02-2.33 |

- **Overlap** clears 1.05 in every run of every case except g4-q38 new-32000 (1.049 in one
  run): 1.13-1.57x on a first load, 1.17-1.51x on a return. It is the largest lead and
  needs the per-layer machinery, so it is split to P5b (below).
- **Setup** is the swap's synchronous prewarm (`lower` spans: 1.7-2.3 s of plan lowering in
  a DeepSeek continuation's 1.9-2.5 s setup, means by case). It rebuilt canonical shapes that reclaim had taken,
  and the request's own units then lowered nothing. Where no prewarm ran, setup is
  0.002-0.007 s. Where one ran, setup_gone is 1.04-2.33x. So the deferred prewarm was built
  and measured (below).
- **Drafter** (`dsd-bolt`: DSpark attached to DeepSeek, n = 2): a first load reads 100.5 GiB
  (8.49 s) against 90.3 GiB (7.64 s) without it, TTFT 11.93 against 10.68 s. A return reads
  17.8 GiB (1.48 s) against 7.7 GiB (0.64 s), TTFT 2.71-2.77 against 1.88 s: the drafter's
  footprint displaces more of the target. Reading the drafter after the first token bounds
  at 1.08x on a first load and at most 1.43x on a return. That is a lead, split to P5b.
- **Load order** without overlap moves nothing before the first token beyond the drafter.

### The deferred prewarm (A/B, the pre-registered rule above)

`m6-p5-ab-1` (`spark`) and `m6-p5-time-2` (`spark-b`), ratios sync / defer from
`parity_gate.py --equiv-bound 0.01` (above 1: defer faster):

| Shape | Cell | Ratio [95% CI] | Status |
| --- | --- | --- | --- |
| q38-g4 (n = 3) | new-2000 TTFT / wall | 3.726x [3.102, 4.476] / 2.851x | faster |
| q38-g4 | first TTFT / wall | 1.040x [1.024, 1.057] / 1.036x | faster |
| q38-g4 | b TTFT / wall | 1.052x [0.998, 1.109] / 1.055x | parity / faster |
| q38-g4 | cont-2000 TTFT | 0.955x [0.807, 1.131] | unresolved |
| q38-g4 | cont-8000 TTFT / wall | 1.032x / 1.133x | unresolved / parity |
| q38-g4 | new-8000 TTFT / wall | 1.033x [0.866, 1.231] / 0.888x [0.759, 1.038] | unresolved |
| g4-q38 | every cell | none paired | unmeasured (RE-155: every sync server refused its first warm-up swap) |
| ds-bolt (n = 2) | cont-2000/8000/32000 TTFT | 2.505x / 2.045x / 2.014x | faster |
| ds-bolt | first TTFT | 1.034x [1.007, 1.063] | faster |
| ds-bolt | new-2000/8000/32000, b TTFT | 0.996-1.039x | unresolved |
| ds-bolt | b wall | 0.973x [0.923, 1.025] | unresolved |

**Verdict: NOT_QUALIFIED.** Under the rule, a TTFT cell clears 1.05 on both pairs, and no
cell measured `slower`. But one shape is unmeasured and several cells are unresolved at
n = 2-3, so it stays an off-by-default arm (`LLMP_DIAGNOSTIC_DEFERRED_PREWARM=1`).

Two costs showed up:
- **Stop latency.** A stopped prewarm finishes the item in flight, so the next request
  waited up to 0.22 s (a DeepSeek plan). This is the likely cause of the unresolved b wall
  and new-8000 wall cells.
- **RE-155.** On `spark-b` it refused 2 of 4 deferred servers and 0 of 4 synchronous ones.
  On `spark` it refused 4 of 4 synchronous Gemma-as-A servers and 1 of 4 deferred Qwen3.8-as-A
  servers. It is not specific to the arm.

A re-gate after RE-155's fix with a finer stop is P5b's (next section).

### The deferred prewarm's re-gate (P5b2)

`m6-p5b2-ab` on `spark` (q38-g4, g4-q38) and `spark-b` (ds-bolt), a narrowed build of main
`e172a98d7` plus this slice's finer stop and `prewarm` span, n = 4 paired ABBA blocks per
shape, no request discarded, no server refused (RE-155 fixed). Ratios sync / defer from
`parity_gate.py --equiv-bound 0.01` (above 1: defer faster):

| Shape | Cell | TTFT ratio [95% CI] | Status | Wall ratio | Status |
| --- | --- | --- | --- | --- | --- |
| q38-g4 | new-2000 | 4.115x [3.756, 4.509] | faster | 3.175x | faster |
| q38-g4 | cont-2000 | 1.069x [1.013, 1.128] | faster | 1.033x | parity |
| q38-g4 | cont-8000 | 1.033x [0.996, 1.072] | parity | 0.994x [0.890, 1.110] | unresolved |
| q38-g4 | new-8000 | 1.077x [0.846, 1.369] | unresolved | 0.942x [0.775, 1.144] | unresolved |
| q38-g4 | first / b | 1.024x / 1.029x | unresolved | 1.021x / 1.035x | unresolved |
| g4-q38 | new-2000 | 1.054x [1.049, 1.060] | faster | 1.024x | faster |
| g4-q38 | b | 1.008x [1.002, 1.014] | faster | 1.009x | faster |
| g4-q38 | first, new-8000, cont-2000, cont-8000 | 0.961-0.996x | unresolved | 0.977-0.998x | unresolved |
| ds-bolt | first | 1.037x [1.009, 1.066] | faster | 1.049x | parity |
| ds-bolt | cont-32000 / cont-2000 / new-8000 / new-32000 / b | 0.997-1.058x | parity | 0.999-1.025x | parity / unresolved |
| ds-bolt | new-2000 / cont-8000 | 1.018x / 0.950x [0.891, 1.013] | unresolved | 1.029x / 0.948x | parity / unresolved |

**Verdict: default on** under the rule written before the run: every shape measured with
4 paired blocks per cell, no cell `slower`, and three TTFT cells `faster` at 1.05x or more
(4.12x, 1.07x, 1.05x). (`parity_gate.py`'s own label is NOT_QUALIFIED, since it counts
unresolved cells as blocking. The pre-registered rule asks only that no cell be `slower`.)

What moved since P5:
- **The setup it moves is now mostly a first use's.** After RE-155's fix (P5b1: plans
  and graphs offered only up to their host charge), a return's synchronous prewarm found
  little to rebuild. A DeepSeek continuation's setup is 0.007 s in both arms (1.9-2.5 s
  in P5), and the deferred prewarm skips its items for plan headroom. What it still takes
  off: q38-g4's new-2000 (sync setup 3.83 s, its canonical shapes rebuilt after B's turn)
  and the first loads' 0.3-0.45 s. Where sync's setup is about 0.005 s, both arms run the
  same path before the first token, and their unresolved cells are run-to-run spread
  (g4-q38 cont-8000's 0.961x has equal setup and reads within 1%).
- **Stop latency** (`stall_s`, the idle prewarm call's end past a request's arrival):
  at most 0.151 s (q38-g4, the B turn after A's return; 0.07 s typical), 0 on g4-q38 and
  ds-bolt. With the finer stop, a stopped call ends after its lowering and leaves its
  capture to the next idle time (`prewarmed 1 hot plans and 0 graphs ... (stopped for
  work)`). One lowering is now the floor: a Qwen3.8 plan's lowering is 0.07-0.15 s and is
  not interruptible.
