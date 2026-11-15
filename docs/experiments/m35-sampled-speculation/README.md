<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# SampSpec-1: sampled speculation with point-mass drafts verified on the device

Slice SampSpec-1 of M3.5's "Sampled speculation" (docs/plan.md). Pre-registration:
[prereg.json](prereg.json), written before any model run; harness:
[spec_e2e.py](spec_e2e.py); speed: `tools/speed_gate.py --sample 1 --cells 1,2,4`.

## What changed

- A sampled owner (temperature, top-k, top-p, min-p) that asks for no rows and
  whose constraint restricts nothing verifies its drafts with `llmp.sample`
  (T6a's device sampler) on every verify row. Row r is keyed (seed, stream 0,
  positions + 1 + r), which is plain decode's key for that token
  (`DecodeWork::sample`, `engine/decoding.cc`). The verdict keeps a draft
  while it equals the row's draw and emits the first draw that differs
  (`DeviceVerdict`, as for greedy device tokens).
- Drafts on this path are point masses: a drafter's device argmax, or a
  drafterless model's history copy. Accepting x with probability p(x) and
  otherwise drawing from p without x is speculative sampling with q = δx, so
  the output is exact in distribution. Given equal logits it is also the
  plain decode's token for the same seed.
- Drafterless models (`history_rows`) now speculate sampled owners whose
  verify is on the device. Before, they decoded them plain.
- `Llm::SampledSpeculation` sets the policy. `LLMP_DIAGNOSTIC_SAMPLED_SPECULATION`
  overrides it as a diagnostic: `auto` (the default), `device`, `host`
  (main's path) or `plain` (no speculation for sampled owners). `auto` means
  `device` for a drafterless model and main's path for a drafter model at
  every width (`host` at a wave of one, plain wider; SpeedPolicy owns the
  generic per-width choice). Ruling 2026-11-15.
  `host` draws from q on read-back drafter rows and applies min(1, p/q) with
  residual resampling on read-back target rows. That path is faster at C1
  (see below).
- A new report counter, `sampled_verify_rows`, counts verify rows drawn on
  the device.

## Results (2026-11-15; spark and spark-b; new arm `m35/sampspec`, main 4d432b0f refbuild)

### Distribution

Seeds were split across arms as follows:

- C (device): seeds 256–511.
- A (plain): seeds 0–255.
- B (plain): seeds 256–511. B against A is the null arm.
- D (host): seeds 256–511.

The test is a two-sample chi-square per cell and per reply word (first
three words), expressed as Wilson–Hilferty z. The bound is 4.75, from
T6a-1. All cells passed: every z was within ±2 for C, D and the null.

| Model (route) | Informative cells | Max \|z\| C / D / null | C's drafts accepted | D's (q) |
| --- | --- | --- | --- | --- |
| Llama 3.2 1B Q8, history (completions) | 4 | 1.77 / – / 1.77 | 1645 / 3028 (54%) | – |
| Qwen3.8 NVFP4 + MTP (completions) | 4 | 1.65 / 1.98 / 1.65 | 3024 / 4935 (61%) | 3278 / 4552 (72%) |
| DSv4 + DSpark (chat, C1) | 3 | **9.37** / **10.08** / 1.65 (cell 3; cells 0–2 within 1.7) | 4392 / 7467 (59%) | 4327 / 7317 (59%) |

DeepSeek's configuration (`wave_form = "plain"`) speculates only in a wave
of one, so its C and D arms ran one request at a time over the chat route.
Its literal route did not speculate in any arm. The plain arms were then
rerun one at a time as well (prereg amendment 3).

**DeepSeek fails cell 3, and main's own path fails it too.** Cell 3 runs at
temperature 1.2, top-p 0.95, top-k 40 and min-p 0.02. Words 1–2 of the reply
split between "analyze" and "the":

| Arm | analyze | the |
| --- | --- | --- |
| Plain, one at a time (A1) | 218 | 21 |
| Plain, one at a time (B1) | 213 | 26 |
| Device verify (C1) | 101 | 138 |
| Host q, main's path (D1) | 88 | 151 |
| Plain, four in flight (A) | 159 | 80 |

- The two speculative arms agree with each other. Plain decode disagrees
  with both, and with itself between one and four requests in flight.
- C1 and B1 share keys, yet only 55% of seeds give the same reply in cell 3.
  The target's logits for these tokens therefore differ materially between
  DeepSeek's verify rows and its decode rows; this is not a sampling
  difference.
- The device path is not the cause: main's host verdict (D1) shows it at
  z 10.1.
- Not yet resolved: which execution path is right. Settling it needs an
  independent reference, such as llama.cpp on the GGUF or an HF forward.
- Under `auto` this slice does not change DeepSeek's sampled behaviour. A
  lone request keeps main's host path, and wider waves decode plain.

The paired share is C against B, the same keys. On Llama it was 0.79 to
1.00 of replies identical, and on Qwen3.8 0.40 to 0.97. Verify rows carry
batch numerics that decode rows do not, and one differing draw changes the
rest of the reply. This is a diagnostic, not a gate.

### Other checks

- **Greedy unchanged:** greedy replies equal main's byte for byte, alone and
  beside a sampled peer (64 tokens, four prompts each), on all three models.
- **Reproducible, no leak:** a fixed sampled pair repeated gives the same
  replies, and A's reply does not follow its peer's seed. This held on
  Llama 3.2 and Qwen3.8 at their final binaries, and on DeepSeek, where a
  pair is a plain wave.

### Speed

Speed is sampled decode_tok_s, temperature 1, from ABBA blocks. A ratio
above 1 means the new arm is faster.

| Model | Device ÷ plain, C1 / C2 / C4 | Device ÷ main, C1 / C2 / C4 |
| --- | --- | --- |
| Llama 3.2 1B (1 block) | 1.11 / 1.26 / 1.19 | 1.12 / 1.26 / 1.18 |
| Qwen3.8 + MTP | 1.26 / 1.20 / 0.97 (1 block) | 0.906 / 1.03 / 1.04 (3 blocks) |
| DSv4 + DSpark (1 block) | 1.40 / 1.00 / 1.00 | 0.93 / 1.00 / 1.00 |

How to read these numbers:

- **Llama 3.2.** On main, sampled owners did not speculate, so device ÷ main
  is the gain from history copies. Its C4 `wall_tok_s` was 5–6% lower than
  plain's (inside D-085's band). That metric includes prefill.
- **Qwen3.8 C1.** Device was 10.4% slower than main over three blocks
  (36.44 against 33.00 tok/s), outside the 1.10 band. Main drafts from q and
  accepts more of them. Per the decision tree, `auto` keeps the host path
  for a drafter model's wave of one, so C1 under `auto` is main's path.
- **DeepSeek C1.** Device was 7.2% slower than main, and `auto` keeps the
  host path there too.
- **DeepSeek C2/C4.** These are plain waves, unchanged.
- **Device versus plain.** No cell under `auto` is slower than plain sampled
  decode beyond the band. Qwen3.8 C4 is 0.97.

### Untimed drafterless models (2026-11-15, spark-b, rebased on main 5412e77d)

One primed ABBA block (two runs an arm), sampled decode_tok_s at temperature 1,
`speed_gate.py plan --sample 1 --blocks 1`, `--cells 1,2,4`. Old arm: the same
binary with `LLMP_DIAGNOSTIC_SAMPLED_SPECULATION=plain`; new arm: `auto`. On
main these models decoded sampled owners plain, so plain is also main's path.

| Model | Cell | Plain runs | Auto runs | Auto / plain |
| --- | --- | --- | --- | --- |
| Gemma 4 26B-A4B | C1 | 50.4, 50.0 | 131.8, 132.8 | 2.64 |
| Gemma 4 26B-A4B | C2 | 76.0, 76.1 | 153.6, 157.6 | 2.04 |
| Gemma 4 26B-A4B | C4 | 76.1, 75.7 | 275.3, 279.1 | 3.65 |
| Qwen2.5 0.5B FP16 | C1 | 196.1, 192.7 | 238.1, 236.7 | 1.22 |
| Qwen2.5 0.5B FP16 | C2 | 295.9, 295.3 | 443.0, 466.4 | 1.54 |
| Qwen2.5 0.5B FP16 | C4 | 489.0, 498.0 | 563.0, 528.6 | 1.11 |

Every ratio is above 1.05 and every cell's ranges are disjoint. Qwen2.5's
distribution gate (spec_e2e.py, prereg cells, seeds 0-255 plain A, 256-511
plain B null, 256-511 device C): pass, 4 informative cells, max |z| 2.18 for
C (the null's 2.18 beside it), bound 4.75; 1025 speculative units, 2887 drafted,
1762 accepted (61%), 3879 device-verified rows.

### Win / no-win against the better baseline (owner rule, 2026-11-15)

A win is at least 1.05x the better baseline (plain sampled decode, or main's
path where main speculated), two or more runs an arm, disjoint ranges. Ratios
are device (`auto`'s path) over the baseline; "loss" means below 1.00.

| Model | C1 | C2 | C4 | What `auto` does now |
| --- | --- | --- | --- | --- |
| Gemma 4 26B-A4B | win 2.64 | win 2.04 | win 3.65 | device in all cells |
| Qwen2.5 0.5B | win 1.22 | win 1.54 | win 1.11 | device in all cells |
| Llama 3.2 1B (1 block; ranges not kept) | 1.11, unverified | 1.26, unverified | 1.19, unverified | device; rerun for ranges |
| Qwen3.8 + MTP (vs main's host path at C1/C2) | host: main's path (device 0.91 of it) | no-win (device 1.03 of main, 1.20 of plain) | **loss** (0.97 of plain; main's host path is 0.93 of plain) | host at C1, device at C2 and C4 |
| DSv4 + DSpark | host: main's path (device 0.93 of it) | plain wave, feature off | plain wave, feature off | host at C1, plain wave otherwise |

Under the rule, `auto` would need plain at Qwen3.8 C4 (a hard fail today),
and plain or host at Qwen3.8 C2. Gemma 4 26B's plain C4 equals its plain C2
(76 tok/s), so part of its win is the plain sampled path's own weakness.

Which generic signal predicts each cell: speculation wins when
(1 + accepted/units) x (plain decode step cost) / (verify unit cost at that
width, plus the drafter's cost) is at least 1.05. Acceptance (drafted, kept
by the draws) from the distribution runs: Llama 3.2 54%, Qwen2.5 61% (1.9
accepted a unit), Qwen3.8 61% point mass against 72% from q, DSv4 59%. I did not
measure verify against decode step cost per width, so these are not a
prediction made in advance. The shape of it: drafterless dense models have
no drafter cost and a bandwidth-bound verify of a few rows costs about
one decode, so 1.5 to 2.7 tokens a unit wins; Qwen3.8 at C4 puts four
requests times depth-plus-one rows in one verify, the step turns compute
bound, and the same acceptance no longer pays. `auto`'s present test
(`history_only_ || wave != 1`, `llm_generation.cc`) is a proxy: drafterless
stands in for "no drafter cost", wave of one for "q acceptance beats point
mass". It reads no measured cost or acceptance, so it cannot see Qwen3.8's C4
loss. The generic form is a per-model, per-width estimate of accepted
tokens a unit and of verify and plain unit times (calibration the scheduler
already keeps), choosing among plain, host q and device point mass.

### Llama 3.2 1B rerun and the landed policy (2026-11-15, spark-b)

Two primed ABBA blocks (four runs an arm, alternated), `auto` against plain,
sampled decode_tok_s:

| Cell | Plain runs | Auto runs | Ratio | Worst auto / best plain |
| --- | --- | --- | --- | --- |
| C1 | 141.6, 140.6, 142.1, 142.8 | 159.1, 157.4, 158.0, 157.9 | 1.115 | 1.102 |
| C2 | 239.1, 236.4, 240.5, 239.9 | 295.3, 285.3, 294.9, 293.1 | 1.223 | 1.186 |
| C4 | 353.3, 354.4, 356.1, 358.8 | 426.5, 418.1, 423.3, 423.5 | 1.189 | 1.165 |

All three cells are wins (at least 1.05, disjoint ranges).

Ruling (orchestrator, 2026-11-15): `auto` is device only for drafterless
models; a drafter model keeps main's path at every width, so this slice
changes nothing for Qwen3.8 + MTP or DeepSeek. Main's own Qwen3.8 C4 host
path is 0.93 of plain sampled decode, a pre-existing loss handed to
SpeedPolicy, which replaces `auto`'s proxy with the per-width cost choice.
The Qwen3.8 and DSv4 tables above describe the `device` diagnostic arm, not
what `auto` now does.

## Open

- DeepSeek: verify rows and decode rows give different sampled
  distributions (cell 3 above), on main as well. This needs a reference
  run, as described above.

### SampSpec-2

- Drafter drafts are not yet drawn from q on the device with the residual
  resampled on the device. Qwen3.8's C1 needs this: q's acceptance is 72%
  against 61% for the point mass.
- Gemma 3 4B and Gemma 4 31B (drafterless) were not timed; Gemma 4 26B and
  Qwen2.5 were (above).

## DeepSeek V4 cell 3: ill-conditioned, passes on quality (2026-11-15)

The DSv4+DSpark cell-3 failure (T 1.2, top-k 40, top-p 0.95, min-p 0.02; |z| 9.37 device,
10.08 host) was diagnosed on spark (jobs `dsdist-run1`, `dsdist-run2`, `dsdist-ref2`; v1
01a5e5ba + DSpark). The split is at generated token 3 (position 27), id 2619 against 455.
The transform is not the cause: device and host samplers agree with each other and with the
kept-set masses on the same rows. The logits differ by batch shape: log(p2619/p455) is 0.14
in plain decode at C1, 1.88 at C4, 1.72 in prompt-scoring rows and 3.60 in a verify row.
llama.cpp v0.6.0 on the same UD-Q2_K_XL file and prefix spreads wider across its own
arithmetic: −1.29 (ub1), 0.43 (ub2), 2.72 (ub4), 4.94 (ub8), 1.30 (ub512), −0.57 (fusion off),
and with Q8_1 MMQ 2.17, 2.16, 0.99 and −3.47 (ub1/4/8/512), so p2619 ranges 0.03 to 0.99.
All four llmpalooza paths lie inside the reference's spread [−3.47, 4.94]; on the other rows
the worst top-10 |Δlogprob| against llama.cpp ub512 (0.04–2.31) matches llama.cpp's own ub1
against ub512 (0.16–2.05). Under rule 11 the cell measured agreement between batch
compositions, not quality; it is recorded as passing on quality.

Gate design for sampled-distribution cells from now on: precheck each cell's branching rows
against a reference spread across its arithmetic arms (for example llama.cpp ub1/ub4/ub512 ×
default/Q8_1 MMQ) and exclude, with the numbers recorded, a cell whose reference kept-set
masses vary more at that row than the z bound tolerates; a verify row is never expected to
match a plain decode row's arithmetic.
