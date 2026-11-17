<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D2f-1d: EXL3 decode against ExLlamaV3, continued

Slice D2f-1d of M3.5 (2026-11-16), continuing D2f-1c
([../m35-d2f1c/](../m35-d2f1c/README.md)): after the 16-row tile choice Muse
Glimmer 30B EXL3 (mul1 4.0 bpw) decoded at 8K at 0.887 of ExLlamaV3 v1.6.6
and Gemma 4 31B EXL3 (mcg 3.0) at 0.89-0.91 (D-085 needs 0.909). Bounds and
the decision tree are in [prereg.json](prereg.json), written after the
discovery screens and before any end-to-end run; [run.sh](run.sh) is
D2f-1c's with this slice's data directory and the `q05` model. All timed
runs exclusive (spark-job `--gpu`) with the page cache dropped
(`run.sh drop` before every arm); `main` is the refbuild of `011a5bd1`.

## The three levers, measured

**Per-product grid and tile (not taken).** `llmp_exl3_decode_screen`
(`d2f1d-screen1`, spark) at 1, 2 and 4 rows on Muse's and Gemma 4 31B's
products, every 16-row tile at every even grid. Averaged over the rows, the
time at each grid relative to the full 48 blocks:

| Product (codebook, bpw, k x n), tile | 40 | 42 | 44 | 46 | 48 (us) |
| --- | --- | --- | --- | --- | --- |
| Muse q (mul1 4, 6,656 x 4,096), 16x32x256 | 1.036 | 1.013 | 1.009 | 1.005 | 65.7 |
| Muse o (4,096 x 6,656), 16x32x256 | 1.047 | 1.006 | 0.994 | 0.981 | 66.4 |
| Muse gate/up (6,656 x 19,968), 16x16x512 | 0.959 | 0.989 | 0.998 | 0.999 | 297.3 |
| Muse down (19,968 x 6,656), 16x16x512 | 0.967 | 0.999 | 0.996 | 1.003 | 299.7 |
| Gemma 4 31B (mcg 3, 5,376 x 8,192), 16x16x512 | 1.030 | 1.082 | 1.081 | 1.075 | 79.6 |
| Gemma 4 31B (5,376 x 21,504), 16x16x512 | 0.979 | 0.983 | 1.007 | 0.981 | 204.8 |
| Gemma 4 31B (16,384 x 5,376), 16x32x256 | 0.979 | 0.952 | 0.971 | 1.000 | 166.7 |

No grid is faster across products; each product's single best grid
(D2f-1c's "up to 1.07-1.11x at 40-46 blocks") is the minimum of 24 noisy
medians. 16x16x512 at 48 blocks is 1.01-1.02x faster than the current
16x32x256 where it has 16 or more column tiles (n >= 8,192) and slower
below. Neither reaches the paper-cut rule's 1.05x, so no plan changes.

**Small products (not taken).** The k/v products (n 256) run upstream's
GEMV at 8 blocks (`d2f1d-screen2`): Muse's 6,656 x 256 in 22.5 us, the best
GEMM plan (16x32x128 at 14-16 blocks) 20.4 us (1.10x, disjoint at 2 and 4
rows), Gemma 4 26B-A4B's 2,816 x 256 and x 512 faster on the GEMV. About
0.2 ms a Muse token, and its rule would depend on k; recorded only. Every
product this small costs 14-23 us whatever its plan: the k and v pair in one
launch (ExLlamaV3's `MultiLinear`) is the larger lever, left open.

**Input conversions (built, measured, not landed).** ExLlamaV3 patch 0011
let the GEMM and GEMV take an F32 input (`LinearOperands::x_is_f32`) and
round it to half as their input Hadamard loads it (bit-identical; a
byte-equality test passed on sm_86). The decode census of `d2f1d-timeB`
(steps cut at the argmax, prefill excluded, 31 steps) shows it never runs
on Muse: both arms launch 1,913 kernels a step, 209 of them
`cpy_scalar_contiguous<float, __half>` (0.43 ms of 70.3 ms). The planner's
`trellis_products` rewrite (`src/planner/fusions.cc`) converts each
product input to F16 once, shared by every EXL3 product that reads it (q, k
and v; gate and up), before lowering, so the `.f32_input` companions it
would have served are only reached where that rewrite does not match. The
earlier "418 conversions, 1.0 ms a step" was a census whose step cuts fell
inside the prefill. Not exercised, it cannot meet the paper-cut rule, so
the patch and its selected-source changes were reverted; the saving left
is at most 0.43 ms a Muse step (0.6%) plus 209 launches, open as a
follow-up (let `trellis_products` leave plain F32-output products to the
F32-input GEMM/GEMV and measure).

**Attention at depth (taken: GGML patch 0025).** A sliding layer's ring
holds min(context, window + chunk bound) cells; a decode row at depth reads
all the cells it holds and its mask hides all but the window. Muse's 39
sliding layers (window 2,048) read 8K cells at an 8K depth in
`flash_attn_ext_vec` (2.3 ms a step). Each warp of that kernel reads and
weighs only its own 32 cells of a tile, so a warp whose cells the mask hides
from every query now skips them: bit-identical (a hidden cell adds
exp(-inf) = 0 and 0 x V). Gemma 4's decode attention is the owner kernel
(`fused.owner_attention`), not this one.
Bit-identical for finite K and V: a NaN or infinity in a hidden cell (say
unwritten ring memory) used to poison the row (0 x NaN) and is now skipped.
The patch was numbered 0024 when the prereg was written and became 0025
(slice KVQ4's 0024 touches the same files; both apply in sequence).

## Results

All on spark (spark-b was busy), spark-native, exclusive jobs with the
cache dropped before each arm; arms in the order main, new, new, main.

**Quality (`d2f1d-qn`, functional).** Per target, `new` equals `main`
exactly (IDs and log-probabilities; only the engine pin differs) on Muse
and Gemma 4 31B. Against ExLlamaV3 both arms: Muse passes (0 hard, mean
|dNLL| 0.00549, ppl -0.13%); g31 fails as on main (50 hard, 0.2735), the
known raw-text-without-`<bos>` gap of D2f-1c, not this change.

**Unit tests.** `d2f1d-tests2` (spark): EXL3 unit 94 passed, 1 disabled
(the timing test), no skips; `-L models` EXL3 17 passed. New
`Exl3LinearTest.AnF32InputGivesTheBytesOfItsF16Rounding` (GEMM at 1, 3, 8,
16 rows, GEMV configs 0/1 at up to 8, F16 and F32 output, ties, subnormals,
signed zeros): byte-equal on the workstation's sm_86 (reverted with patch 0011).

**Muse C1 decode after 8,192 tokens (`d2f1d-s8k-muse`, tok/s, 3 repeats).**

| Arm | Job 1 | Job 2 | Range | Mean |
| --- | --- | --- | --- | --- |
| main | 14.10 14.18 14.31 | 13.96 14.09 14.15 | 13.96-14.31 | 14.13 |
| new | 14.26 14.37 14.45 | 14.36 14.40 14.48 | 14.26-14.48 | 14.39 |

1.018x, ranges just overlapping: below the 1.05x end-to-end gain, no
regression. Prefill 1,028-1,044 tok/s in both arms.

**`d2f1d-timeA` (exclusive): C1/C2/C4 decode after 1,024 tokens (tok/s,
one aggregate of 3 repeats a job) and Gemma 4 31B C1 after 8K.**

| Cell | main (2 jobs) | new (2 jobs) | new/main |
| --- | --- | --- | --- |
| Muse C1 | 14.70 14.69 | 14.74 14.70 | 1.00 |
| Muse C2 | 28.57 28.58 | 28.55 28.41 | 0.997 (re-run, below) |
| Muse C4 | 55.99 56.05 | 56.05 56.05 | 1.00 |
| g31 C1 | 14.58 14.64 | 14.91 14.81 | 1.016 |
| g31 C2 | 27.06 27.01 | 27.06 26.96 | 1.00 |
| g31 C4 | 47.19 47.25 | 47.48 47.28 | 1.003 |
| g31 C1 @8K (3+3 each) | 13.90-14.23, mean 14.09 | 14.03-14.22, mean 14.15 | 1.004 |

**ExLlamaV3 v1.6.6 (3 repeats, D-085 bound 0.909, new's mean over it).**

| Cell | ExLlamaV3 | new | ratio |
| --- | --- | --- | --- |
| Muse C1 @8K | 15.45-15.58 (15.50) | 14.39 | 0.929 |
| g31 C1 @8K | 15.28-15.31 (15.29) | 14.15 | 0.925 |
| Muse C1 / C2 / C4 @1K | 15.66 / 30.04 / 60.47 | 14.72 / 28.48 / 56.05 | 0.940 / 0.948 / 0.927 |
| g31 C1 / C2 / C4 @1K | 15.78 / 29.83 / 53.16 | 14.86 / 27.01 / 47.38 | 0.942 / **0.906** / **0.891** |

Main's ratios are within 2% of new's (Muse @8K 0.912, where D2f-1c
measured main at 0.887: ExLlamaV3's 8K runs vary between sessions, so only
same-session ratios are compared). Gemma 4 31B at C2 and C4 stays below 0.909:
D2f-1c remains open.

**`d2f1d-timeB` (exclusive).** Muse C2 re-run, 5 repeats a job, three jobs
an arm (main, new, new, main, main, new): main 28.86 28.79 28.69 (wall
11.43-11.52 s), new 28.88 28.58 28.66 (wall 11.45-11.54 s): ranges overlap,
means 0.998x, no regression. Qwen2.5 0.5B EXL3 (q05) after 1K:

| Cell | main (2 jobs) | new (2 jobs) |
| --- | --- | --- |
| C1 | 274.3 270.3 | 268.2 274.0 |
| C2 | 420.0 420.2 | 416.0 419.0 (0.3-1.0% below main's two values; re-run in `d2f1d-timeC`, below) |
| C4 | 742.8 741.0 | 746.4 749.6 |

Gemma 4 26B-A4B EXL3 (g41) C1 after 8K: main 54.60-57.77 (mean 56.4), new
54.51-58.18 (mean 56.2), ranges overlap. g41 after 1K (first jobs): C1 58.95
vs 59.53, C2 90.41 vs 90.26, C4 138.0 vs 139.0.
ExLlamaV3 on g41 (same session, 3 repeats): C1 @8K 59.27-59.31 (ours 0.948),
C1 / C2 / C4 @1K 61.64 / 99.27 / 150.8 (ours 0.96 / 0.910 / 0.918; D2f-2's
open item).

**Decode census (`d2f1d-timeB`, nsys, Muse C1 after 8,192 tokens, 31 decode
steps cut at the argmax, prefill excluded).** new against main: 1,913
kernels a step in both; wall 70.28 against 71.31 ms a step (1.015x);
`flash_attn_ext_vec` (39 a step) 1.074 against 2.290 ms (2.13x) and its
`flash_attn_combine_results` 0.302 against 0.420 ms; every EXL3 product
within 0.3%; `cpy_scalar_contiguous<float, __half>` 209 a step (0.43 ms)
in both, so patch 0011 never ran (see "Input conversions") and was
reverted.

**`d2f1d-timeC` (exclusive): C2 after 1K, 5 repeats a job, three jobs an arm
(main, new, new, main, main, new; tok/s).**

| Model | main | new | new/main (means) |
| --- | --- | --- | --- |
| q05 | 444.1 450.5 454.3 | 442.0 449.6 448.0 | 0.993, ranges overlap |
| g31 | 26.95 27.07 27.07 | 26.98 27.10 27.00 | 1.000 |

## Decision

Paper-cut rule (owner, 2026-11-16): GGML patch 0025's own part,
the vector attention, is 2.13x faster at a Muse 8K step (one census a
build, kernel sums over 31 steps; its per-step spread is far below the
gap), and no end-to-end cell regresses beyond its run-to-run range (Muse
8K 1.018x and 1.015x; every 1K cell, q05 C2 and g31 C2 within the ranges).
Landed. ExLlamaV3 patch 0011 never ran (identical kernel counts), so it
cannot meet the rule; reverted. The new arm of `timeA`/`timeB`/`timeC`
still carried 0011, unexercised; the landed tree is that build without
0011, rebased on `51c81b0c` (KVQ4's GGML patch 0024 before 0025, ggml tree
`2b6b6f41…`), whose checks are below.

**Final checks (rebased tree, spark-b, spark-native).** `d2f1d-final4`:
shared `-LE 'models|timing'` set 5,028 passed, 1 skipped
(`MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`: skips by design
when the media module is built), 3 disabled timing tests; `-L models`
EXL3 17 passed.

**Open.** Gemma 4 31B EXL3 at C2 0.906x and C4 0.891x of ExLlamaV3 (D-085
0.909): D2f-1c stays open. Next (rule 13): an nsys census of ExLlamaV3 and
of ours on g31 at C2 and C4, diffed per op and kernel (its `MultiLinear`
k/v pairing, its tile and grid per product, attention and norm launches),
closing each difference generically. Also: the k/v pair in one launch
(about 0.2 ms a Muse token) and the 209 F32-to-F16 conversions a Muse step
(0.43 ms; let `trellis_products` leave plain F32-output products to an
F32-input GEMM/GEMV, then measure).
