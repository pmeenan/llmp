<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# B-while-A under each switching policy (M6 S3)

Status (M6 S3, 2026-12-18): run (`m6-s3-time-2`, `spark-b`). Every policy
does what the plan says it is for, within the bounds written before the run;
the one pre-registered expectation that missed (run-to-completion never
pauses A) missed because the starvation bound fired as designed. The
defaults stand on this evidence; the owner keeps or changes them (D-069).

## The question

One user's agent is busy on model A when a request for model B arrives
(D-069's B-while-A scenario). When does B start, what does that cost A, and
how much does the node page, under each switching policy
([runtime-serving.md](../../runtime-serving.md#switching-policies), D-069
as amended by its M6 S1 note)? The results decide whether the defaults
stand: priority-aware, the 30-second quantum (`model_turn_seconds`), the
5-second minimum run and the 60-second starvation bound.

## What is measured

`tools/switching_bench.py` (tests in `tools/tests/test_switching_bench.py`).
Per cell, C requests for A (C = 1 or 2) start together; once every one has
streamed its first token, and `--arrival` 2 s later, C requests for B are
sent; all run to their ends. Every request is a greedy literal completion
(`/v1/completions`, `ignore_eos`), so each one's work is the same number of
tokens in every arm: A's a long generation, B's a prompt and a short reply.
Before each cell a short B request then a short A request leave A resident
and B's plans warm (and, over memory, B displaced by A), as after a user's
earlier switch. Each arm is one server (fresh data directory) per shape and
block; the arms run in 3 alternating blocks (the arm order forward, then
reversed, then forward), so n = 3 per arm and cell.

Every number comes from S2's breakdown, taken from a trace capture (D-147)
around each cell: each request's `breakdown` and `paged` spans
(runtime-serving.md "Request breakdown") and the node's `swap` spans. The
client's clock is recorded as a cross-check only.

| Metric | From the breakdown |
| --- | --- |
| B TTFT | B's `ttft_us` (arrival to its first token), mean over B's C requests |
| B done | B's span (arrival to its end), mean |
| A added | A's `paging_us` + `paused_us` (the switch back and the time set aside for B's turn), mean; A's own work is the same in every arm |
| Wall | the cell's first arrival to its last end |
| Node paged | every `swap` span's `read_bytes` + `spilled_bytes` (weights and state read, state spilled), each swap once |
| Swaps | the node's `swap` spans in the capture |

A request's `paged` bytes are its swap unit's, charged in full to every
request that rode that swap (`AccountUnit`): at C2 the two A requests share
one swap back and the two B requests one swap in, so a sum over requests
counts each swap twice. The node's own `swap` spans count it once.

### Shapes

Only artifacts already imported on `spark-b` (nothing staged or imported
for this):

- **Over memory** (`over`): A is DeepSeek V4 Flash 0731 UD-Q2_K_XL
  (`deepseek`, `a7d4b845…`, 91 GB), B Nemotron 3.5 Bolt 74B-A9B
  (`34b5d1ed…`, 21 GB), a large model and a medium one. They do not fit
  together: in the probe B's swap read 8.0 GB of weights and spilled
  0.87 GB of state, and the return read about as much (partial eviction).
  A decodes 2,700 tokens a request (about 35 s alone at C1).
- **Fit** (`fit`): A is Nemotron 3.5 Bolt, B Gemma 2 (`gemma2`,
  `d80f1ad8…`, 2.6 GB): both stay resident, a switch moves no bytes. A
  decodes 7,000 tokens a request (about 35 s alone at C1).

Every model: context 8,192, 2 slots. A's prompts are about 200 tokens, B's
about 2,000 with 128 tokens out. Each slot's prompt is the same in every arm
and block (A's i-th request always reads the same text, and so does B's), so
the arms differ only by policy: a first attempt with a fresh prompt per cell
saw DeepSeek take 34.6 s to 72.5 s of compute for the same 2,700 tokens at
C1 (Results). The literal route reuses no prefix, so a repeated prompt gains
nothing. A heavier over-memory pair, DeepSeek with
Mistral Small 4 MXFP4 (`017caadc…`, 67 GB; 57 GB read a switch), was probed
but not run here: it would double the run's length.

### Arms and cells

| Arm | Configuration | Cells |
| --- | --- | --- |
| `rtc` | `[client] switching_policy = "run_to_completion"` | C1, C2 |
| `ts` | `[client] switching_policy = "time_slicing"` | C1 |
| `pa` | the defaults (priority-aware, quantum 30 s, minimum run 5 s, bound 60 s) | C1, C2; A background (C1, C2) |
| `guards` | defaults, with A's per-alias override `[models.a] model_turn_seconds = 10` and `[client] starvation_bound_seconds = 20` | C1; B background (C1) |

A's class and B's are interactive unless the cell says background
(`llmp-request-class: background`). Time-slicing runs at C1 only: with every
request interactive the default is the same rule, so `pa` C2 stands for it.
The `guards` arm scales the starvation bound down so that a background B
reaches it while A still runs (the 60 s default would need an A over a
minute long in every cell); its background-B cell also shows that A's
quantum is not a background waiter's (priority-aware pauses interactive
work for background work only at the bound). One `--gpu` job, 3 blocks,
about 55 minutes (each A outlasts the 30 s quantum, which is the point).
Concurrent execution across co-resident models (P4's lanes) is not measured
here; another arm is one more entry in the harness's `ARMS`.

## Expectations and bounds (written before the run, D-079)

What the plan and D-069 say each policy is for, with the times it implies.
`q` is the pause point (into A's turn), `s` B's arrival into A's turn,
`σ` a switch's paging, `W` A's work:

- **Run-to-completion** wins A's completion (never paused, A added ≈ 0),
  the wall time and the bytes paged (one switch, A to B), and loses B's
  TTFT: B starts when A ends (B TTFT ≈ `W − s + σ` + B's first-token
  compute).
- **Time-slicing** bounds B's wait by the quantum whatever the class: B
  TTFT ≈ `30 − s + σ` + first-token compute. It costs A B's turn plus,
  over memory, a second switch (A added ≈ `σ_AB + B's work + σ_BA`) and
  more bytes (both switches).
- **Priority-aware (the default)** behaves as time-slicing when every
  request is interactive (equal within noise: means within 5% or ranges
  overlapping); with A background and B interactive it pauses A after the
  minimum run (B TTFT ≈ `max(5 − s, 0) + σ` + first-token compute, far
  below time-slicing's); with A interactive and B background it pauses A
  only at the starvation bound (below).
- **Per-alias override:** A's `model_turn_seconds = 10` is A's quantum
  for an interactive B (B TTFT ≈ `10 − s + σ` + first-token compute).
- **Starvation bound:** a background B is not paused for by A's quantum
  (interactive A); the node's bound, 20 s in `guards`, pauses A at `s + 20`
  into its turn (B TTFT ≈ `20 + σ` + first-token compute), never refuses.

Here `s` is A's time to first token plus 2 s, and `σ` B's own `paging`
(its swap unit; about 0 in the fit shape).

Bounds: an expected B TTFT holds within ±(1 s + 10%) of the value computed
from the run's own measured `σ`, `s` and first-token compute; "A added ≈ 0"
holds within 0.5 s; one policy beats another on a metric when its mean is
better and the n = 3 ranges do not overlap (rule 11's three-runs-per-arm
test). Every request decodes exactly its tokens (`ignore_eos`) and the
trace drops nothing, or the cell is discarded and reported.

**What decides the defaults.** The default stands if every expectation above
holds in both shapes. D-069 reopens if "pausing causes reload traffic that
cancels its latency benefit": over memory, time-slicing's (and the
default's) gain in B's TTFT over run-to-completion is compared with A's
added completion time and the extra wall time and bytes. A default that loses
where the plan says it should win is a finding to investigate, not a setting
to tune.

## Results

`spark-b` (GB10, driver 580.196.07, CUDA 13.0), one exclusive job
(`m6-s3-time-2`, 2026-12-18, 53 minutes, page cache dropped before it),
narrowed build (`-DLLMP_CUDA_ARCHITECTURES=121`) of `e542f9345` with this
harness. 3 alternating blocks (rtc ts pa guards, then reversed, then
forward), both shapes per block; every cell clean (each request decoded
exactly its tokens, every breakdown present, no trace drops). The table is
condensed from `tools/switching_bench.py summary`, which prints every
column as mean [min, max] of n = 3 and also A's completion time; here
seconds, with the range kept where it decides a comparison; node paged in
GiB (the node's `swap` spans: read + spilled, each swap once) with the
swaps in the cell. "A compute" is A's
own device work (first token and after); "Wall less A" is the cell's wall
time less A's compute, which is what B and the switches added to the cell.

| Shape | Arm | Cell | B TTFT | B done | A added | A compute | Wall | Wall less A | Node paged (swaps) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| over | rtc | C1 | 33.28 [33.23, 33.32] | 34.43 | 0.00 | 34.19 | 37.16 [37.07, 37.26] | 2.98 | 8.36 (1) |
| over | ts | C1 | 29.09 [29.06, 29.12] | 30.20 | 4.91 [4.88, 4.93] | 34.20 | 39.13 [39.10, 39.18] | 4.93 | 16.03 (2) |
| over | pa | C1 | 29.16 [29.14, 29.19] | 30.28 | 4.96 [4.90, 5.01] | 34.20 | 39.18 [39.12, 39.23] | 4.98 | 16.04 (2) |
| over | pa | C1, A background | 3.93 [3.88, 3.96] | 5.17 | 3.62 [3.59, 3.64] | 34.48 | 38.11 [38.08, 38.18] | 3.64 | 15.98 (2) |
| over | guards | C1 (A's quantum 10 s) | 9.10 [9.07, 9.12] | 10.30 | 3.71 | 34.36 | 38.09 | 3.73 | 15.97 (2) |
| over | guards | C1, B background (bound 20 s) | 21.81 [21.67, 21.89] | 23.19 | 3.85 | 33.92 | 37.79 | 3.87 | 15.92 (2) |
| over | rtc | C2 | 46.19 [46.09, 46.31] | 47.64 | 0.00 | 46.28 | 50.96 [50.88, 51.08] | 4.68 | 8.44 (1) |
| over | pa | C2 | 29.06 [29.04, 29.08] | 30.56 | 4.58 [4.57, 4.60] | 46.24 | 51.50 [51.42, 51.57] | 5.26 | 16.00 (2) |
| over | pa | C2, A background | 4.18 [4.15, 4.20] | 5.64 | 5.13 | 46.52 | 52.35 | 5.83 | 16.02 (2) |
| fit | rtc | C1 | 36.63 [31.63, 39.14] | 37.43 | 0.00 | 38.70 [33.71, 41.22] | 39.70 | 1.00 [1.00, 1.00] | 0 (0) |
| fit | ts | C1 | 27.95 [27.90, 28.03] | 28.75 | 0.98 [0.97, 0.98] | 36.32 [33.84, 41.22] | 37.32 | 1.00 [0.99, 1.01] | 0 (0) |
| fit | pa | C1 | 27.93 [27.92, 27.94] | 28.73 | 0.98 [0.98, 0.99] | 33.92 | 34.92 | 1.01 [1.00, 1.01] | 0 (0) |
| fit | pa | C1, A background | 2.96 [2.92, 2.98] | 3.32 | 0.52 | 31.64 | 32.18 | 0.54 | 0 (0) |
| fit | guards | C1 (A's quantum 10 s) | 7.96 [7.91, 8.01] | 8.77 | 0.99 | 36.28 | 37.29 | 1.02 | 0 (0) |
| fit | guards | C1, B background (bound 20 s) | 20.24 [20.22, 20.25] | 20.58 | 0.51 | 33.79 | 34.34 | 0.54 | 0 (0) |
| fit | rtc | C2 | 60.42 [60.41, 60.42] | 61.00 | 0.92 [0.91, 0.92] | 63.38 | 64.37 | 0.99 | 0 (0) |
| fit | pa | C2 | 27.88 [27.87, 27.90] | 28.46 | 0.91 [0.91, 0.92] | 63.64 | 64.62 | 0.97 | 0 (0) |
| fit | pa | C2, A background | 2.94 [2.94, 2.96] | 3.41 | 0.76 | 60.90 | 61.70 | 0.80 | 0 (0) |

Each switch over memory read 7.7–8.4 GiB (B's swap: 7.5 GiB of weights and
0.8 GiB of state spilled, `σ` 0.74–0.86 s; A's return: 7.7 GiB, 0.73–2.03
s). The client's clock agrees with the breakdown's B TTFT to 0.01 s in every
row.

**Node bytes (corrected after review).** `m6-s3-time-2`'s record kept each
request's `paged` bytes but not the node's `swap` spans, and a C2 cohort's
two requests each carry their shared swap's whole bytes, so the first
version of this table summed C2's swaps twice (16.87, 31.99 and 32.04 GiB).
In every C2 cell of that record both members of each cohort carry identical
bytes and one swap, so the node's bytes are one member's share: the C2
values above. C1 requests ride separate swaps, so their sums were already
the node's. A one-block functional rerun of the over-memory cells with the
swap spans captured (`m6-s3-bytes-1`, `spark-b`, beside other functional
jobs, so not timing) confirms both: per-request sums equal the node's at C1
and are exactly twice it at C2, node paging 15.6–15.8 GiB in 2 swaps for
every pausing cell and 8.8 GiB in 1 swap for run-to-completion at C1 and
C2. Its times agree with the table's to 0.6 s.

### Expectations, by policy

Expected B TTFT from each row's own `s` (2.73 s over memory and 2.27 s fit
at C1; 3.32 and 2.49 s at C2), `σ` and B's first-token compute (over: 1.0 s
at C1, 1.6 s at C2; fit: 0.17 and 0.31 s):

- **Run-to-completion** — holds. It wins A (A added 0.00 over memory), the
  wall time (37.16 against time-slicing's 39.13 s at C1, 50.96 against
  51.50 at C2, ranges apart) and the bytes (one swap, 8.4 GiB, against the
  default's two, 16.0 GiB, at C1 and at C2, where each cohort shares its
  swap), and loses B's TTFT: 33.28 s (expected 33.27) at C1,
  46.19 (46.17) at C2. Co-resident, its wall less A equals time-slicing's
  (1.00 s both): there a pause costs nothing in total. **One miss:** fit C2
  A added 0.92 s, not 0: A's C2 work (63.4 s) outlasted the 60 s starvation
  bound counted from B's arrival, so the bound paused A 0.9 s before its end
  (B TTFT 60.42 s, expected 60 + 0.31 = 60.3). That is rule 11's bound
  winning under every policy, as designed; the expectation should have
  carried the bound for any A over a minute.
- **Time-slicing** — holds. B's wait is bounded by the quantum: 29.09 s
  (expected 30 − 2.73 + 0.81 + 0.98 = 29.06) over memory, 27.95 s (27.90)
  co-resident. It costs A B's turn and, over memory, a second switch: A
  added 4.91 s, the wall 1.97 s more than run-to-completion's, twice the
  bytes.
- **Priority-aware (the default)** — holds. With every request interactive
  it is time-slicing (C1: 29.16 against 29.09 s over memory, 27.93 against
  27.95 co-resident, 0.2%). With A background and B interactive it pauses A
  after the 5 s minimum run: B TTFT 3.93 s over memory (expected 5 − 2.73 +
  0.77 + 0.85 = 3.89), 2.96 s co-resident (2.91), 7–9x sooner than
  time-slicing, for 3.6 s of A's time over memory. At C2 the same: 4.18 s
  and 2.94 s.
- **Per-alias override** — holds. A's `model_turn_seconds = 10` is A's
  quantum: B TTFT 9.10 s (expected 9.03) over memory, 7.96 s (7.90)
  co-resident.
- **Starvation bound** — holds. A background B is not paused for by A's
  10 s quantum (the quantum is for a waiter of A's class) and waits for the
  node's 20 s bound: B TTFT 21.81 s (expected 20 + 0.86 + 0.88 = 21.74) over
  memory, 20.24 s (20.15) co-resident; it reorders, nothing was refused.
  The 60 s default fired in the fit C2 run-to-completion row above.

### What decides the defaults

The default behaves as the plan says everywhere it was measured, so it
stands on this evidence. D-069's reopening test, over memory: a pause at the
quantum gains B `W − 30 + …` and costs A a round trip (B's swap, B's work, A's
return: 4.6–5.0 s here, 16 GiB). At C1, where A had only about 4 s left at
the quantum, B gained 4.19 s and A lost 4.91 s (the wall 1.97 s); at C2,
with 16 s left, B gained 17.13 s for A's 4.58 s (the wall 0.54 s). So
pausing pays when the running work has more left than a round trip costs,
and does not near its end; co-resident a pause costs A only B's own work
(0.98 s) and nothing in total.

The quantum and the minimum run weigh neither side of that. D-069 weighs a
running request's remaining work against both switch costs (to the waiter
and back) only in its deadline guard, for a request with a known deadline.
Weighing them in every pause would be a switch-cost-aware policy change
beyond D-069, and only half of it is at hand: the switch cost is known in
advance from the catalog (bytes to page in, measured rates), but the running
work's remainder generally is not (`max_tokens` bounds it only loosely; this
run knew it only because `ignore_eos` fixes every request's length). That is
a suggestion for the owner, not a change S3 makes. Nor does the run argue
for moving the 30 s quantum or the 5 s minimum run, whose right values depend
on how long agents' turns run, which this workload does not sample.

### Other observations

- **A first attempt** (`m6-s3-time-1`, killed after block 0's over-memory
  arms) gave every cell fresh prompts: DeepSeek took 34.6 s of compute for
  2,700 tokens in some cells and 50.3 and 70.7 s in others at C1, slow from
  the first token (before any pause), so the arms' A times were not
  comparable; with each slot's prompt fixed (this run) DeepSeek's C1
  compute is 33.7–34.7 s in every arm. Why some prompts decode at half
  speed in this over-memory pair was not isolated here. That attempt also
  lost one C2 cell's second A breakdown: the harness stopped the capture as
  the last response's end reached it, before the driver recorded that
  request's spans (RE-127); the harness now waits a second first.
- **Nemotron Bolt's decode rate differs by server start:** in the fit shape
  its 7,000 tokens took either 31.3–34.0 s or 38.8–41.2 s of compute per
  server, whatever the policy (`fit rtc` C1 slow in 2 of 3 blocks, `fit pa` C1 in none),
  which is why the fit rows compare B TTFT, A added and wall less A rather
  than wall. Not isolated here.
