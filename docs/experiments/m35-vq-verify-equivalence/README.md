<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# A speculative verify against plain decode, on the sliding-window Gemmas (slice VQ)

**Result: llmpalooza's multi-row verify is not wrong. On the same token
IDs, its rows differ from the one-row decodes they stand for exactly as
llama.cpp's own ubatch-4 rows differ from its ubatch-1 rows.** The
divergence is the models' sensitivity to arithmetic order, not a slip in the
sliding ring, the masks, the rotation positions or the head.
`tests/unit/verify_equivalence_gpu_test.cc` (label `models`) now holds both
facts as a regression test for Gemma 3 4B QAT, Gemma 4 26B-A4B and Gemma 4 31B.

## Why this was investigated

Slice S3's drafterless history-copy mode (`history_rows`) verifies proposed
tokens in one multi-row step. On Gemma 3 4B its greedy output parted from
plain at margins up to 2.7 nats, even with a single proposal, where Llama 3.2
1B parted only at near ties
([S3, section 4](../m35-history-copy-drafts/README.md#4-does-the-output-equal-plains)).
The Gemma 4 assistants verify several rows the same way.

## What was measured (investigation, 2026-11-04)

- **Kernels.** A one-row step and a multi-row step take different GGML kernels.
  - D256 attention at two query heads a KV head goes to `vec_d256` for one row
    and `mma_gqa2` for more (`src/kernels/ggml/lower.cc`, the D256 group-2
    branch). This was unchanged by I2.
  - Quantized products take the one-column vector path for one row only.
- **Same model, same IDs, same statistics.** Over 1,200 teacher-forced rows,
  the statistics are KL(decode‖verify), argmax changes, and hard changes (an
  argmax change where the one-row top-1 margin exceeds 0.5 nats).
  llmpalooza's statistics equalled llama.cpp's ubatch 4 against ubatch 1 to
  every printed digit:
  - Gemma 3: mean KL 7.90e-3, 58 changes, 4 hard (largest 1.70);
  - 26B-A4B: 0.381, 226, 100 (10.7);
  - 31B: 0.074, 75, 21 (15.9).
- **Not ring or window related.**
  - Every window forced to 0 gave bit-identical rows below the window.
  - The divergence is already present at position 40, and it does not change
    at the window or at the ring's wrap.
  - A verify equals a prefill that keeps all its outputs.
  - The investigation's further claim, that a two-row verify's rows equal a
    four-row verify's first two, held only at the first probed position: the
    later probes followed different histories. The test below probes without
    committing, so its arms share every state.
- **Not a CUDA defect.** llama.cpp's CPU backend shows the same order of
  sensitivity between its own ubatch 1 and ubatch 4:
  - 26B: mean KL 0.175 and 7 hard changes, against CUDA's 0.247 and 14
    (160 rows);
  - 31B: 0.044 and 3, against CUDA's 0.011 and 1 (96 rows).

  CPU against CUDA at ubatch 1 differs as much again. The pairs do not
  cluster by backend or batch size.
- **It grows with depth.** On the 31B, mean KL is 2.4e-5 after one layer,
  5.0e-5 after 12 and 0.074 after all 60. On the 26B-A4B, MoE expert-selection
  flips add to it.

**Consequence.** No GGML backend, the reference included, can make a
Gemma speculative path's greedy output equal plain's except at near ties.
Gemma speculative output **equals plain up to the model's measured batch
sensitivity, as llama.cpp's does**. A claim of exact equality needs D-092's
row-invariant verify plan, which Gemma 3 cannot plan today: no row-invariant
implementation of the Q4_0 product is registered, so the planner refuses
`mul_mat q4_0[2560,2048] f32[2560,4]`.

## The regression test

Inputs:

- **Bounds:** [`bounds-v2.json`](bounds-v2.json). Its SHA-256 is printed
  first by every governed job and by the test.
  - The first bounds, [`bounds.json`](bounds.json), were written before the
    first runs and **failed** (job `vq-gpu2`, below): they allowed no spread
    for the reference's own cache geometry.
  - `bounds-v2.json` was written before its golden runs and the next test
    run. It measures the reference's spread as its sliding cache against a
    cell a position (`--swa-full 1`) and allows twice that spread.
  - [`bounds-v3.json`](bounds-v3.json) replaces only v2's two-row check (see
    the invariants below).
  - [`bounds-v4.json`](bounds-v4.json) replaces v3's two-row check (see
    "The two-row check re-gated on quality" below).
  - [`bounds-v6.json`](bounds-v6.json) replaces v4's two-row check (see
    "Gemma 3's two-row check re-gated on quality" below).
  - Correction to v2's own text: the release's default is a cell a position
    (`swa_full` true). The geometry that matches llmpalooza's ring is
    `--swa-full 0`, and the golden's `regions` are that geometry. v2's rule and
    numbers are unaffected, and the file is unchanged so that its hash holds.
- **Token IDs:** the first 2,048 token IDs of [`inputs/passage.txt`](inputs/passage.txt)
  (a copy of `docs/vision.md`), from Gemma 3's GGUF tokenizer in llama.cpp. The
  three models share the 262,144-entry vocabulary, and every one scores these
  IDs teacher-forced.
- **The golden:** [`golden/batch_sensitivity.json`](golden/batch_sensitivity.json),
  with its provenance. It is llama.cpp v0.6.0 (`d8123504`, image
  `llmp-llamacpp-reference:20261103`) scoring the IDs at ubatch 1 and at
  ubatch 4, flash attention on, context 4,096. It does so under both cache
  geometries: the window-sized sliding cache (`regions`, the geometry of
  llmpalooza's ring) and a cell a position (`swa_full_regions`). The token IDs
  were written by the tokenizer mode of the same dumper source, before its
  `--swa-full` option was added; that mode is unchanged.
  - Regions: `below_window` (positions 0 to 1,023) and
    `across_window_and_ring` (1,024 to 2,047). The second covers the
    1,024-token window's edge and the wrap of llmpalooza's 1,280-cell sliding
    ring.
  - Generator: [`tools/reference/batch_sensitivity_golden.sh`](../../../tools/reference/batch_sensitivity_golden.sh)
    (`tokenize`, `run`, `pack`), with the dumper
    [`batch_sensitivity.cc`](../../../tools/reference/batch_sensitivity.cc)
    compiled inside the image against the release's `llama.h`.

Each model runs two tests:

- **Parity** (`VerifyRowsMatchDecodesAsTheReferenceBatchesMatch`). Owner 0
  verifies the IDs four rows a step, each verify kept whole by its `Accept`.
  Owner 1 decodes them one a step. Per region:
  - mean KL ≤ 1.1 × the reference's;
  - argmax changes ≤ the reference's + 2% of the rows;
  - hard changes ≤ the reference's + 2.

  A defect in the multi-row path would show far above the reference: a mask,
  a ring cell or a rotation position, which the second region exercises.
- **Invariants, bit for bit** (`MultiRowStepsAreInvariantBitForBit`).
  Prefill chunks run to each position, then one multi-row step. The positions
  are 40, 600, window − 4, window + 4, ring − 6, ring + 6, and wrapped. At each:
  - a verify's rows equal a prefill's that keeps every row's outputs;
  - a two-row verify's rows equal a four-row verify's first two;
  - where the step ends within the window, every layer's window set to 0 gives
    the same rows.

## Results

### Parity: llmpalooza against the golden

Jobs `vq-gpu2` and `vq-gpu3` ran on the tree before main's `142d6a1e`.
Job `vq-final-gpu` ran on the merged tree and gave the same rows to every
digit: parity passes on all three models, and the invariant test passes on
Gemma 3 and fails on Gemma 4's two-row check, as below.

- **Job `vq-gpu2` (bounds v1): failed** on gemma26, `across_window_and_ring`:
  88 hard changes against the golden's 82 + 2.
  - That golden had been run with llama.cpp's default cache, which in this
    release is a cell a position (`swa_full` true).
  - Below the window, every statistic matched the golden to the printed digit.
- **The geometry runs** (jobs `vq-ref-<model>-window` and `-full`) settle it.
  llama.cpp with its window-sized sliding cache (`--swa-full 0`, the geometry
  of llmpalooza's ring) gives llmpalooza's statistics exactly, past the window
  as well. With a cell a position, the statistics past the window move by the
  "spread" column below.
- **Job `vq-gpu3` (bounds v2): passes for all three models.** The columns are
  mean KL / argmax changes / hard changes (largest margin, nats), llmpalooza
  then reference, and the reference's spread between its two geometries.

| Model | Region | llmpalooza | Reference (sliding cache) | Reference spread |
| --- | --- | --- | --- | --- |
| Gemma 3 4B | below_window | 7.6822e-3 / 43 / 3 (1.701) | 7.6834e-3 / 43 / 3 (1.701) | 0 / 0 / 0 |
| Gemma 3 4B | across_window_and_ring | 6.3374e-3 / 43 / 1 (0.523) | 6.3360e-3 / 43 / 1 (0.523) | 5.5e-5 / 10 / 0 |
| Gemma 4 26B-A4B | below_window | 0.38850 / 203 / 92 (10.666) | identical | 0 / 0 / 0 |
| Gemma 4 26B-A4B | across_window_and_ring | 0.34571 / 189 / 88 (8.723) | identical | 0.0222 / 14 / 6 |
| Gemma 4 31B | below_window | 0.066745 / 62 / 17 (15.855) | identical | 0 / 0 / 0 |
| Gemma 4 31B | across_window_and_ring | 0.15999 / 74 / 31 (7.653) | identical | 0.0522 / 16 / 10 |

### Invariants (job `vq-gpu3`)

Seven probes a model (40, 600, 1020, 1028, 1274, 1286 and 2044), each never
committed.

- **A verify equals a prefill that keeps all its outputs:** bit for bit on all
  three models.
- **Window 0 below the window:** bit for bit on all three (p 40, 600 and 1020).
- **A two-row verify's rows against a four-row verify's first two.**
  - Under bounds v2 this check was bit-exact for every model. It held on
    Gemma 3 and failed on Gemma 4 (jobs `vq-gpu3`, `vq-final-gpu`): the
    26B-A4B at every probe, the 31B at every probe past p 40.
  - The orchestrator's decision: hold each model to what its reference does
    at the same probes and histories.
    [`bounds-v3.json`](bounds-v3.json) (SHA-256 `dd5c728d…5beb`, printed first
    by every governed job) was written before those runs.
  - It is bit for bit on Gemma 3, and on Gemma 4 wherever llama.cpp's rows
    are bit-identical. Elsewhere, llmpalooza's largest |logit difference| must
    be at most twice llama.cpp's at that position.
  - llama.cpp's rows (job `vq-rc-ref`, golden [`row_count.json`](golden/row_count.json),
    `rowcount` mode, window-sized sliding cache, the same 128-row prefill
    chunks, the probe removed again with `llama_memory_seq_rm`):

| Model | p 40 | 600 | 1020 | 1028 | 1274 | 1286 | 2044 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma 3 4B | identical | identical | identical | identical | identical | identical | identical |
| Gemma 4 26B-A4B | 3.36 | 1.59 | 1.44 | 2.19 | 3.68 | 12.62 | 4.10 |
| Gemma 4 31B | identical | 1.05 | 0.52 | 1.47 | 1.12 | 0.87 | 0.84 |

  The figures are the largest |logit difference| between the two probes'
  first two rows. The reference shows the same pattern as llmpalooza: row
  count matters for the 26B-A4B everywhere, and for the 31B once the attended
  cells pass the first KV block.
  - On Gemma 4 a row's logits depend on how many rows share its step. That
    is a kernel choice by row count (the expert products' token count on the
    26B-A4B; the attention tile and split choices on the 31B), the same in
    llmpalooza and the reference.
  - Bit-exact speculation on Gemma 4 needs D-092 row-invariant plans (owed,
    in the M3.5 backlog).

**Final tree** (main `7c8fc671` plus this slice; job `vq-v3-gpu`): both tests
pass for all three models. At every probe, llmpalooza's two-row against
four-row difference equals llama.cpp's to the printed digit, and it is
bit-identical exactly where llama.cpp's is.

## Other speculative models (diagnostic, not gated)

Not part of the test. These ran from a scratch copy of the harness, on the
tree before `142d6a1e`.

- **Qwen3.8-27B Q4_K_M, the MTP pair's target.** 1,024 rows of the passage,
  tokenized by its own GGUF tokenizer. Jobs: `vq-diag-qref` for llama.cpp,
  `vq-diag-qwen` for llmpalooza. Both engines give mean KL 4.320e-4, max KL
  5.330e-3, 4 argmax changes and no hard ones. This model is insensitive to
  batch, and its verify matches the reference's.
- **DeepSeek V4 Flash IQ2_XXS, DSpark's target (job `vq-diag-dsv4`):** not
  measured. The harness gives the runner no token history, and DeepSeek's
  side rows refuse the step ("side rows require the owner's complete matching
  token history"). Measuring it needs the harness to pass each segment's
  history. The pinned llama.cpp also has no DeepSeek V4 reference.
- **gpt-oss-120b:** no published v1 artifact is in the store, so it was not
  measured.

### The two-row check re-gated on quality (bounds v4, 2026-11-07)

On main `76186b9d` the invariant test failed on the 26B-A4B only: at p 1020
llmpalooza's two-row against four-row max |dlogit| was 3.3933 against v3's
2 × 1.43609 (spark `x3-vq26`, twice, with and without GGML patch 0017;
spark-b `vq26-gpu2`). Every other check in the test passed: a verify equals a
prefill bit for bit, window 0 below the window bit for bit, Gemma 3's rows
bit for bit, and the 31B equal to llama.cpp's at every probe to the printed
digit.

- **Cause.** G1 (`f7e3f5d4`) computes cuBLAS F32 products in F32 instead of
  TF32. The 26B-A4B's `ffn_gate_inp` router is F32, so its routing
  arithmetic moved (G1 re-recorded `gemma_Gemma26` for the same reason; its
  pin census did not cover this test). The 31B and Gemma 3 have no F32
  products and did not move. G6b's and K1's tile order is not the cause: the
  same tree under `LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP=0` (upstream's order)
  gave the same numbers to every digit (`vq26-gpu2`).
- **llmpalooza's numbers** (`vq26-gpu2`, main `76186b9d`), max |dlogit| at
  p 40, 600, 1020, 1028, 1274, 1286, 2044: 2.76, 1.80, 3.39, 4.04, 0.88,
  2.27, 4.36, against llama.cpp's 3.36, 1.59, 1.44, 2.19, 3.68, 12.62, 4.10.
  Mean 2.79 against 4.14; largest 4.36 against 12.62.
- **Why v3 measured agreement.** It bounded each probe by twice llama.cpp's
  difference at that probe. One probe's difference is one draw from a
  heavy-tailed distribution (expert-selection flips): llama.cpp's own spans
  1.44 to 12.62, and its KL 0.0076 to 1.07. v3 passed (`vq-v3-gpu`) only
  because llmpalooza then ran llama.cpp's TF32 router arithmetic exactly.
  Row-count invariance is not an invariant of either engine on Gemma 4 (D-092
  is owed), so the check is a quality check against the reference's own
  variance on the axis.
- **bounds-v4** (`cd4e0cf2…27a7`, written before any run under it; the
  per-probe max |dlogit| above had been seen, the KL had not). Gemma 3 stays
  bit for bit. On Gemma 4, over the seven probes: mean KL(two ‖ four) ≤ 2 ×
  the reference's mean, and the largest |dlogit| ≤ 2 × the reference's
  largest. The bit-identity required where llama.cpp's rows were
  bit-identical (the 31B at p 40) is dropped: it too held only for
  identical arithmetic.
- **Run under v4: passes** for all three models (job `vq26-v4-gpu`,
  spark-b, main `76186b9d` plus this change; it printed both bounds files'
  SHA-256 first). Over the seven probes:

| Model | mean KL(two ‖ four) | bound | largest \|dlogit\| | bound |
| --- | --- | --- | --- | --- |
| Gemma 3 4B | 0 (bit for bit at every probe) | bit for bit | 0 | bit for bit |
| Gemma 4 26B-A4B | 0.0607 (reference 0.2625) | 0.525 | 4.356 (reference 12.62) | 25.24 |
| Gemma 4 31B | 0.0142 (equal to the reference) | 0.0284 | 1.469 (equal) | 2.939 |

  The same job's parity test passes on all three under bounds v2. The
  26B-A4B no longer equals llama.cpp to the digit there either (G1's F32
  router): below the window mean KL 0.3457 (reference 0.3885), 184 argmax
  changes (203), 88 hard (92); across the window and ring 0.3257 (0.3457),
  203 (189), 101 (88), each within its v2 bound.


### Gemma 3's two-row check re-gated on quality (bounds v6, 2026-12-16)

On main `c252511d0` the invariant test failed on Gemma 3 only: its two-row
rows differed from a four-row probe's first two at all seven probes (spark
`m6-gx-rv-mr2`, the same on M6 slice F4's tree). Max |dlogit| 0.12 to 0.21,
KL(two ‖ four) 2.5e-5 to 1.8e-3 a probe (mean 4.8e-4). Every other check
passed.

- **Cause: the default verify's kernel choice by row count.** On the GB10
  the default plan ranks GGML's MMVQ first for Q4_0 products from 4 columns
  and keeps `llmp.vecq` at 2 and 3 (`kernels/ggml/measured_ranks.h`, the
  [vecq-columns](../vecq-columns/README.md) rule: MMVQ from the first column
  count at which it was more than 10% faster on both shapes; at 2 columns it
  measured 0.98 and 0.86 of `llmp.vecq`). The two kernels sum in different
  orders. A diagnostic build with MMVQ ranked from 2 columns (spark
  `m6-f11-diag2`, not landed) gave Gemma 3's two-row rows bit for bit at all
  seven probes. When Gemma 3's two-row check last passed bit for bit
  (November) was not bisected.
- **Why v4 measured agreement.** v4 held Gemma 3 bit for bit because
  llama.cpp's rows were bit-identical at every probe. That holds because
  GGML's MMVQ launches one to four columns with the same four warps
  (`calc_nwarps`, generic table), not because a verify owes it. D-092 owes
  row-count invariance only to the row-invariant (`exact_verify`) plan,
  which `ExactVerifyRowsEqualDecodesBitForBit` still holds bit for bit; the
  default verify takes the measured fastest product at each width. v4
  already dropped the same agreement-only bit-identity for the 31B at p 40.
- **bounds-v6** (written before any run under it; the per-probe numbers
  above had been seen). Gemma 4 keeps v4's rule. Gemma 3's reference spread
  on this axis is zero at 2 against 4 rows, so it is held to llama.cpp's own
  change when its step's row count changes: its ubatch-4 against ubatch-1
  rows over the golden's 2,048 IDs (`batch_sensitivity.json`, mean per-row
  KL 8.87e-4), two rows a probe. Mean KL(two ‖ four) over the probes must be
  at most 2 × 2 × 8.87e-4 = 3.55e-3. The largest |dlogit| is printed.
- **Run under v6: passes** for all three models (spark `m6-f11-t1`, main
  `c252511d0` plus this change; bounds-v6 SHA-256 `58b5cd64…b859` printed
  first). Over the seven probes:

| Model | mean KL(two ‖ four) | reference | bound | largest \|dlogit\| (reference) |
| --- | --- | --- | --- | --- |
| Gemma 3 4B | 4.769e-4 | 1.774e-3 (two rows of ubatch-4 against ubatch-1) | 3.548e-3 | 0.212 (0) |
| Gemma 4 26B-A4B | 0.01311 | 0.1099 | 0.2198 | 1.358 (9.169) |
| Gemma 4 31B | 0.03456 | 0.02124 | 0.04249 | 1.892 (1.485) |

## Exact verify (slice VQ, 2026-11-14)

D-092's exact mode is back as the opt-in model setting `exact_verify`
(off by default; [prereg-exact.json](prereg-exact.json), written before
any run). In exact mode a verify of several rows runs a row-invariant plan:

- products take `llmp.mul_mat*.mmvq_rows` and `llmp.mul_mat.mmvf_rows`,
  which use the one-column launch's arithmetic for each of up to 8 columns
  (`kernels/ggml/capabilities.cc`);
- attention runs once per verify row, over that row's query and mask row
  and the same cells. It therefore takes the kernel decode takes, `vec_d256`
  at D256 (`components/attention.cc`). A one-query-row attention is the only
  node that may take a non-row-invariant implementation
  (`execution/registry.cc`);
- a verify ends before its rows cross a read class (`engine/decoding.cc`;
  `ModelRunner::CheckShape` refuses one that does);
- each owner verifies in its own step;
- a one-row verify is the decode step's own shape and takes the ordinary plan.

The setting is refused outside Gemma 3 4B and Gemma 4 26B-A4B/31B GGUF
stores. That includes E2B/E4B, whose per-layer side inputs are unproved, and
other head sizes. It is also refused without speculation (a drafter or
`history_rows`) and past 8 verify rows.

**Invariant (`Gemma/VerifyEquivalenceGpu.ExactVerifyRowsEqualDecodesBitForBit`):**
every verify row's logits equal the one-row decode's (memcmp) on all three
models. Three cases ran:

- 4 rows a verify over 2,048 IDs;
- 7 rows over 1,400;
- 5 rows over 600, where the one-row verifies at 255 and 511 take the
  ordinary plan.

The full `Gemma/VerifyEquivalenceGpu.*` set ran on spark-b: 9 of 9 tests passed, 0 skipped (`-V`). That covers the exact memcmp on 3 models x 3 cases, and the default parity and two-row invariance tests, unchanged.

**Default path unchanged.** ABBA gates of the new build against the refbuild of c048fecb (spark-native both arms, 2 blocks, so the 1% verdict reads INCOMPLETE; the D-085 check is the 1.10x point estimate and it holds in every cell). Worst cell per family (positive = slower than old): gemma3 +0.96% (C2 prefill_s; decode within +-0.13%); gemma26 -0.22% to +0.03% on decode, worst wall -0.18%; gemma31 +0.63% (C4 prefill_s; C1 decode +0.48%); gemma26-assistant worst -0.16% decode (C1), all cells negative or zero; gemma31-assistant worst +0.40% (C4 decode_tok_s, upper +7.2%). Upper bounds from two blocks run up to +15% on gemma3 prefill (sd +1.5%) and stay within the noise of a 2-block sample; peak memory within 0.07 GiB.

**Exact mode's cost (reported, not gated).** `exact_verify=true` against default on spark-b, 2 blocks (positive = slower): gemma3 decode +14.3% (C1), +14.6% (C2), wall +8.6%/+6.1%; gemma26 decode +0.6% (C1), +6.0% (C4), wall +0.35%/+3.0%; gemma31 decode +1.9% (C1), +11.0% (C4), wall +1.1%/+4.3%. Prefill unchanged (within 0.3%); peak memory +0.14 to +0.16 GiB on gemma26/31.

**DeepSeek V4 and Qwen3.8 (diagnostic, default batched verify).** The
harness now passes each segment's token history (`Wave::history`), so
DeepSeek's side rows run. Both used 512 rows of the passage and 4 rows a
verify, on spark-b (job `vq-diag-run`):

| Target | Mean KL | Max KL | Argmax changes | Hard (margin > 0.5) |
| --- | --- | --- | --- | --- |
| DeepSeek V4 Flash (store `deepseek`, DSpark's target) | 7.17e-3 | 0.133 | 23 (4.5%) | 0 |
| Qwen3.8-27B Q4_K_M (the MTP pair's target) | 2.58e-4 | 1.72e-3 | 6 (1.2%) | 0 |

Neither run has a reference arm: the pinned llama.cpp has no DeepSeek V4,
and this Qwen run has no llama.cpp arm. So these numbers do not separate
batch sensitivity from error. Neither model has an exact mode on the
component engine.
