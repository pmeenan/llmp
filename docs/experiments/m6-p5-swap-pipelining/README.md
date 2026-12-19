<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Swap pipelining and load order (M6 P5)

Status (M6 P5, 2026-12-19): measured. Per-layer overlap and drafter-last loading are
leads, split to P5b. The deferred prewarm is built as an off-by-default arm: it did not
qualify (RE-155 cut its pairs).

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

A re-gate after RE-155's fix with a finer stop is P5b's.
