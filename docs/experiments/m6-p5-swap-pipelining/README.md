<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Swap pipelining and load order (M6 P5)

Status (M6 P5b4, 2026-12-19): deferred prewarm is on by default (P5b2). Per-layer swap overlap
(P5c built the layer-sliced execution foundation; P5c2 wired it end-to-end as an opt-in arm) and
drafter-last loading and reclaim (P5b4) are implemented as off-by-default diagnostic arms
(`LLMP_DIAGNOSTIC_PER_LAYER_SWAP_OVERLAP=1`, `LLMP_DIAGNOSTIC_DEFERRED_DRAFTER=1`). See the
Results sections below for exact ABBA measurements and verdicts.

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

## Per-layer swap overlap (P5c2): bounds (written before its run, D-079, rule 11)

The arm `overlap` (`ServingOptions::per_layer_swap_overlap`,
`LLMP_DIAGNOSTIC_PER_LAYER_SWAP_OVERLAP=1`) partitions the incoming model's closure into
first-use groups (`workspace`, `state`, `runtime`, `prelude`, `layer_0..L-1`, `head`, `aux`),
commits early once the prefix before `layer_0` is resident and validated, and runs the first
prefill unit layer-sliced (`StepProgram::Slices` / `RunSlice`) waiting on each layer group's
completion (`GroupEvent` via `LaunchWork::wait_events`, contiguous already-ready slices
coalesced). `base` is the default load-then-run swap (with P5b2's deferred prewarm on).

- **P5 overlap upper bounds (reference):** q38-g4 1.13-1.49x, g4-q38 1.05-1.57x, ds-bolt
  1.09-1.51x (TTFT / (TTFT - min(reads, first prefill unit))).
- **Method.** `swap_ttft_bench.py run --arms base,overlap --blocks 3` (ABBA: base, overlap,
  overlap, base, ...; n = 3 paired blocks), one `--gpu` job per Spark on a narrowed
  `-DLLMP_CUDA_ARCHITECTURES=121` build: `spark` q38-g4 and g4-q38 (lengths 2,000 and 8,000),
  `spark-b` ds-bolt (lengths 2,000, 8,000 and 32,000). `swap_ttft_bench.py gate --ref base
  --arm overlap`, then `tools/parity_gate.py --equiv-bound 0.01`, ratios base / overlap
  (above 1: overlap faster).
- **Default on** only where no cell (TTFT or wall) is `slower` and TTFT cells win by a real
  crossover (>= 1.05x, or smaller gain with n >= 3 non-overlapping ranges; rule 11) expressible
  as measured capability/crossover limits (never model allowlists).
- **Otherwise** it stays an off-by-default diagnostic arm (`LLMP_DIAGNOSTIC_PER_LAYER_SWAP_OVERLAP=1`),
  these numbers recorded cleanly.

## Drafter-last loading and reclaim (P5b4): bounds (written before its run, D-079, rule 11)

The arm `drafter_last` (`ServingOptions::deferred_drafter`, `LLMP_DIAGNOSTIC_DEFERRED_DRAFTER=1`)
separates separate drafter weight sets (`weight_sets[1..]`, e.g. DeepSeek's DSpark) from the
target's activation closure so the target commits and serves its first token without waiting for
drafter weights to page in, keeps speculation disabled (plain decode; `ModelRunner::Admit` also
refuses stage `>= 1`) until the drafter weights load asynchronously after the first token and
validate (`CheckDrafterPlaces`), and ranks idle drafter weights strictly ahead of their target's
weights in `memory::ReclaimOrder`. `drafter_sync` (`LLMP_DIAGNOSTIC_DEFERRED_DRAFTER=0`) is
today's full-closure load and LRU weight reclaim.

- **P5 drafter upper bounds (reference):** `dsd-bolt` `first` `1.08x` (reads 100.5 vs 90.3 GiB),
  returns up to `1.43x` (reads 17.8 vs 7.7 GiB).
- **Method.** `swap_ttft_bench.py run --arms drafter_sync,drafter_last --blocks 3` (ABBA:
  `drafter_sync`, `drafter_last`, `drafter_last`, `drafter_sync`, ...; n = 3 paired blocks), one
  `--gpu` exclusive job on `spark-b` on a narrowed `-DLLMP_CUDA_ARCHITECTURES=121` build: `dsd-bolt`
  (A DeepSeek V4 Flash 0731 UD-Q2_K_XL `a7d4b845…`, drafter DSpark `ece99a8e…`, B Nemotron 3.5 Bolt
  74B-A9B `34b5d1ed…`; lengths 2,000, 8,000 and 32,000). `swap_ttft_bench.py gate --ref
  drafter_sync --arm drafter_last`, then `tools/parity_gate.py --equiv-bound 0.01`, ratios
  `drafter_sync / drafter_last` (above 1: `drafter_last` faster). Note: `q38-g4` on `spark` has
  in-artifact MTP heads inside `weight_sets[0]` rather than a separate drafter artifact, so
  `dsd-bolt` is the staged separate-drafter pair.
- **Default on** only under P5's pre-registered rule: no cell (TTFT or wall) is `slower`, and at
  least one TTFT cell is `faster` with a ratio of at least `1.05x`, every cell having at least 3
  paired blocks.
- **Otherwise** it stays an off-by-default diagnostic arm (`LLMP_DIAGNOSTIC_DEFERRED_DRAFTER=1`),
  these numbers and the diagnosis recorded cleanly.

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

### Per-layer swap overlap (P5c2, ABBA)

Runs on narrowed `-DLLMP_CUDA_ARCHITECTURES=121` builds, one `--gpu` job per Spark,
n = 3 paired ABBA blocks (`base,overlap`): `spark` `m6-p5c2-ab-s3` (q38-g4 and g4-q38,
lengths 2,000 and 8,000, 0 errors), `spark-b` `m6-p5c2-ab-b6` (ds-bolt, lengths 2,000,
8,000 and 32,000, 0 errors). `parity_gate.py --equiv-bound 0.01`, ratios base / overlap
(above 1: overlap faster).

| Shape | Case | base ttft_s | overlap ttft_s | base paging_s / unit_s | overlap paging_s / unit_s | TTFT ratio [95% CI] | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| q38-g4 | first | 6.699 | 6.814 | 5.706 / 0.843 | 0.195 / 6.374 | 0.9832x [0.9699, 0.9966] | slower |
| q38-g4 | new-2000 | 1.484 | 1.585 | 0.995 / 0.393 | 0.517 / 0.924 | 0.9360x [0.8531, 1.0269] | unresolved |
| q38-g4 | new-8000 | 1.916 | 2.016 | 1.141 / 0.676 | 0.590 / 1.328 | 0.9502x [0.7967, 1.1332] | unresolved |
| q38-g4 | cont-2000 | 1.599 | 1.609 | 1.150 / 0.312 | 0.551 / 0.864 | 0.9938x [0.8343, 1.1838] | unresolved |
| q38-g4 | cont-8000 | 1.561 | 1.522 | 1.153 / 0.285 | 0.547 / 0.791 | 1.0245x [0.9220, 1.1384] | unresolved |
| q38-g4 | b | 2.677 | 2.670 | 0.556 / 1.598 | 0.223 / 1.903 | 1.0028x [0.9441, 1.0651] | unresolved |
| g4-q38 | first | 4.724 | 4.705 | 2.488 / 1.670 | 0.167 / 3.998 | 1.0040x [0.9842, 1.0242] | parity |
| g4-q38 | new-2000 | 1.249 | 1.299 | 0.387 / 0.589 | 0.119 / 0.809 | 0.9633x [0.8321, 1.1151] | unresolved |
| g4-q38 | new-8000 | 2.656 | 2.702 | 0.452 / 1.700 | 0.137 / 1.983 | 0.9829x [0.9113, 1.0601] | unresolved |
| g4-q38 | cont-2000 | 1.274 | 1.240 | 0.420 / 0.464 | 0.131 / 0.505 | 1.0273x [0.9155, 1.1527] | unresolved |
| g4-q38 | cont-8000 | 1.924 | 1.952 | 0.620 / 0.487 | 0.255 / 0.485 | 0.9849x [0.8976, 1.0807] | unresolved |
| g4-q38 | b | 1.421 | 1.438 | 0.684 / 0.634 | 0.279 / 1.057 | 0.9895x [0.9149, 1.0702] | unresolved |
| ds-bolt | first | 10.650 | 10.412 | 7.748 / 2.685 | 0.132 / 10.085 | 1.0219x [0.8943, 1.1677] | unresolved |
| ds-bolt | new-2000 | 1.869 | 1.949 | 0.691 / 0.992 | 0.168 / 1.602 | 0.9588x [0.9215, 0.9976] | slower |
| ds-bolt | new-8000 | 2.906 | 2.942 | 0.745 / 1.981 | 0.159 / 2.614 | 0.9877x [0.9660, 1.0099] | unresolved |
| ds-bolt | new-32000 | 7.326 | 7.369 | 0.747 / 6.387 | 0.165 / 7.003 | 0.9941x [0.9801, 1.0082] | unresolved |
| ds-bolt | cont-2000 | 1.785 | 1.814 | 0.728 / 0.777 | 0.167 / 1.111 | 0.9835x [0.9661, 1.0013] | unresolved |
| ds-bolt | cont-8000 | 1.892 | 1.806 | 0.734 / 0.872 | 0.162 / 1.137 | 1.0468x [0.9529, 1.1499] | unresolved |
| ds-bolt | cont-32000 | 1.929 | 1.862 | 0.752 / 0.886 | 0.183 / 1.155 | 1.0354x [0.9766, 1.0978] | parity |
| ds-bolt | b | 1.716 | 1.743 | 0.800 / 0.825 | 0.187 / 1.417 | 0.9834x [0.9511, 1.0167] | unresolved |

(Wall ratios: `g4-q38/new-8000/wall` `1.0375x [1.0005, 1.0758]` `faster`,
`g4-q38/cont-2000/wall`, `g4-q38/first/wall`, `ds-bolt/cont-32000/wall` `parity`,
all remaining wall cells `unresolved`. Overall `parity_gate.py` label: `NOT_QUALIFIED`.)

**Verdict: keep off by default** (`ServingOptions::per_layer_swap_overlap = false`,
diagnostic arm `LLMP_DIAGNOSTIC_PER_LAYER_SWAP_OVERLAP=1`). Under the rule written
before the run, no TTFT cell cleared `>= 1.05x` with separated ranges and two TTFT
cells were `slower` (`q38-g4/first/ttft` `0.9832x`, `ds-bolt/new-2000/ttft` `0.9588x`).

What the measurement proved:
- **Early commit and progressive serving work end-to-end across all three shapes (0 errors):**
  `paging_s` collapsed (`q38-g4 first` 5.706 -> 0.195 s, `g4-q38 first` 2.488 -> 0.167 s,
  `ds-bolt first` 7.748 -> 0.132 s), and post-commit `Clear()` / lease shrinking
  (`RefreshRequest` calling `ReplaceRequestLease` while `held.loading` is empty) and
  `SwapProgram` skipping already-committed groups `< commit_after` ran cleanly across
  every block.
- **Why overlap did not reach P5's 1.05-1.57x upper bounds:** three of the four
  models are routed MoE (`q38`: 48 `ffn.moe`, `ds`: 43, `bolt`: 40), so
  `program.routed() != nullptr` causes `StepTransaction::Queue` to fall through to
  `swap->finish()` before the prefill unit runs, moving the layer-read wait from
  `paging_s` into `first_unit_s` while paying `+15-43 ms` extra `setup_s` (`ds-bolt`
  0.008 -> 0.051 s, `q38-g4` 0.006 -> 0.040 s, `g4-q38` 0.003 -> 0.018 s; `g4-q38
  cont-8000` also had 0.301 s `setup_s`). Dense `g4` (`ffn.moe: 0`) also absorbed
  ~2.33 s of its 2.45 s page-in inside `first_unit_s` (1.670 -> 3.998 s; 1.0040x
  parity); the ABBA harness did not yet record `slices_run`, so multi-slice execution
  on `g4` is not claimed from that run; in `WeightFilesServingGpu` on dense `gemma3`,
  `last_swap_slices_run()` was also `0` and the in-request post-commit failure test hit
  `FinishInFlightSwap`'s `"a later load group failed after commit"` rather than
  `wait_group`'s per-group error, confirming `StepTransaction::Queue` fell through to
  `swap->finish()` on `gemma3` as well. Structurally, three costs in the current
  sliced path also suppress overlap even when a model slices: (1) host-side readiness
  waiting (`wait_group`) blocks until a group is already `kReady`, leaving
  `LaunchWork::wait_events` empty rather than queuing dependent slices ahead on device
  fences; (2) per-slice `SliceJob` synchronizes retirement between slices; and
  (3) `RunSlice` invalidates/rebinds scratch per slice instead of carrying a single
  prefill run. Follow-up (M7 / P5c3): record `slices_run` / `early_committed` in
  `swap_ttft_bench.py`, switch to device-side fence chaining without per-slice host
  retirement waits, diagnose dense `g4`, and add routed MoE layer slicing
  (`routed() != nullptr`) before re-gating.

### Drafter-last loading and reclaim (P5b4, ABBA)

Run on a narrowed `-DLLMP_CUDA_ARCHITECTURES=121` build on `spark-b`, one `--gpu` exclusive job,
n = 3 paired ABBA blocks (`drafter_sync,drafter_last`), `dsd-bolt` (lengths 2,000, 8,000 and
32,000, `max_tokens = 16`, 0 errors, 0 problems, 0.000 s idle-prewarm `stall_s`): `m6-p5b4-ab4`.
`parity_gate.py --equiv-bound 0.01`, ratios `drafter_sync / drafter_last` (above 1:
`drafter_last` faster).

| Case | `drafter_sync` ttft_s | `drafter_last` ttft_s | `sync` reads_s / GiB | `last` reads_s / GiB | TTFT ratio [95% CI] | TTFT status | Wall ratio [95% CI] | Wall status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| first | 11.841 | 10.344 | 8.491 / 100.48 | 7.645 / 90.40 | 1.1447x [1.1094, 1.1811] | faster | 1.0144x [0.9817, 1.0482] | parity |
| new-2000 | 2.689 | 1.793 | 1.414 / 16.87 | 0.568 / 6.77 | 1.4994x [1.4594, 1.5405] | faster | 0.8640x [0.8402, 0.8885] | slower |
| new-8000 | 3.930 | 2.947 | 1.426 / 17.00 | 0.582 / 6.93 | 1.3315x [1.0361, 1.7110] | faster | 0.9171x [0.7461, 1.1273] | unresolved |
| new-32000 | 8.811 | 7.379 | 1.428 / 17.02 | 0.582 / 6.92 | 1.1941x [1.1805, 1.2078] | faster | 1.0070x [0.9945, 1.0197] | parity |
| cont-2000 | 3.006 | 2.092 | 1.425 / 17.00 | 0.580 / 6.91 | 1.4362x [1.3344, 1.5457] | faster | 0.8768x [0.8202, 0.9374] | slower |
| cont-8000 | 4.006 | 3.133 | 1.427 / 17.01 | 0.580 / 6.92 | 1.2786x [1.2076, 1.3538] | faster | 0.8850x [0.8481, 0.9236] | slower |
| cont-32000 | 8.531 | 7.608 | 1.430 / 17.04 | 0.583 / 6.95 | 1.1213x [1.0997, 1.1433] | faster | 0.9344x [0.9179, 0.9512] | slower |
| b (n = 18) | 2.439 | 2.439 | 1.410 / 17.33 | 1.407 / 17.31 | 0.9999x [0.9747, 1.0257] | unresolved | 1.0014x [0.9776, 1.0258] | unresolved |

(Overall `parity_gate.py` label: `NOT_QUALIFIED`.)

**Verdict: keep off by default** (`ServingOptions::deferred_drafter = false`, diagnostic arm
`LLMP_DIAGNOSTIC_DEFERRED_DRAFTER=1`). Under P5's pre-registered rule (no cell, TTFT or wall,
`slower`), four short-reply (`max_tokens = 16`) `wall` cells measured `slower` (`new-2000`
`0.8640x`, `cont-2000` `0.8768x`, `cont-8000` `0.8850x`, `cont-32000` `0.9344x`).

What the measurement proved:
- **Both mechanisms work cleanly end-to-end (0 errors, 0 catalog-coverage violations):** every
  `a` TTFT cell cleared `>= 1.12x` (`first` `1.145x`, `new-2000` `1.499x`, `cont-2000` `1.436x`,
  `new-8000` `1.332x`, `cont-8000` `1.279x`, `new-32000` `1.194x`, `cont-32000` `1.121x`),
  exceeding P5's `1.08x`/`1.43x` upper bounds. On every return, the reclaim order took DSpark
  ahead of DeepSeek's target weights, cutting return reads from `16.87-17.04 GiB` (`1.41-1.43 s`)
  to `6.77-6.95 GiB` (`0.57-0.58 s`). `CheckCoverage` caught that DSpark's `fc.weight` (51 MiB)
  is read by target `stage 0` during tap projection (`EmbeddingProjectsTap`); adding the general
  `StepSource::TargetReadDrafterExtents` hook (implemented via `components::BuildStep` for
  `stage 0` `kPrefill`/`kDecode` and forwarded by `StagedStepSource`) kept `fc.weight` in the
  target closure and deferred the remaining `10,332.0 MiB` (`10.09 GiB`) until after token 0,
  re-enabling speculation after `1.584-1.645 s` (`model a: deferred drafter ready (10332.0 MiB in
  1.584-1.645 s); speculation on`).
- **Why short-reply (`max_tokens = 16`) `wall` cells lost:** `15` plain decode tokens on
  DeepSeek finish in ~`1.2 s`, faster than the `1.59-1.65 s` async background load of DSpark's
  `10.09 GiB`. So in `ab4` every `drafter_last` reply finished all `16` tokens plain
  (`speculative_units: 0, greedy_tokens: 128`) before speculation re-enabled, trading DSpark's
  ~`0.85 s` decode win against the `0.86-0.91 s` TTFT win (plus reclaim/read contention during
  decode); mid-generation re-enable on long replies is therefore not yet measured in this ABBA.
  `first` (`1.0144x` parity) and `new-32000` (`1.0070x` parity) broke even even at 16
  tokens. Starting the async load during prefill or gating on generation length (`max_tokens`) is
  a follow-up before turning on by default.
- **Harness fix:** `tools/swap_ttft_bench.py` now captures one trace per prompt length (4
  requests each) so large models that leave little `MemAvailable` (default trace ring
  `MemAvailable / 64`) do not wrap and drop the earliest request breakdowns (`m6-p5b4-ab`).
