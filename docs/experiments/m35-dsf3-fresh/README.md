<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DSF-3: Clef GGUF decisions gated on implementation spread (RE-090)

Owner ruling 2026-11-21: re-gate `ClefFlashQ80AgainstLlamaCpp` (case 1 in a batch of 2, 0.00377) and
`ClefImagesQ4KmAgainstLlamaCpp` (case 0, 0.00147) on the native path's **implementation spread**.
DSF-2's bounds (`max(old-tile distance, llama.cpp distance)` + the F32 truth's own spread, 0) never
sampled how far equally accurate implementations of the same operation land from each other, and
these decisions amplify 1e-9 rounding to about 1e-3.

Files: `prereg.json` (the rule, written before any native run; amendment 1 disclosed), `bounds-spread.json`
(the fresh records' bounds, with each case's D and S), `flash-q8_0/` and `clef-q4_k_m/` (llama.cpp v0.6.0's
fa-on/off answers), `flash-q8_0-f32/` and `clef-q4_k_m-f32/` (the same-weights F32 truths, `-fa off -ctk f32
-ctv f32`, own composition spread 0), `fresh-*-requests.json`. Tooling: `clef_gguf_golden.sh` with
`FRESH=1` (FRESH_REQUESTS, FRESH_IMAGE_REQUESTS in `clef_gguf_golden.py`), `clef_spread_bounds.py`.

## Rule

Per record c: `bound(c) = D(c) + S(c)` over the comparison arms, never the default. D is the largest per-option
|p - T|, S the largest per-option difference between any two answers to c, over every cell (solo and each
composition holding c) of two arms: `tile64` (`LLMP_DIAGNOSTIC_FA2_TILE=64x64`, new in this slice: XM2d's
predecessor, the 64 x 64 D256 tile everywhere) and `ggml` (`LLMP_DIAGNOSTIC_FA2_PREFILL=off`: GGML's own
kernels; DSF-2 called this arm "the previous tile", it is a third implementation, and its D equals DSF-2's
D_base). The judged arm is the default (XM2d's 64 x 32 tile where the grid exceeds the SM count; records of
385 rows or more). Added, as G4's `--truth-additive` does.

## Fresh records (the gate)

Six text records for Clef-Flash Q8_0 (191, 274, 223, 705, 986, 144 tokens; long: 3 and 4) and five image
records for Clef Q4_K_M (565, 825, 885, 995 tokens with 1-3 images, 236 text only; all long), none used by
DSFAIL or DSF-2, each native token count equal to llama.cpp's. Largest |p - T| over solo and all compositions:

| arm, case | tile64 | ggml | bound = D + S | default (XM2d tile) |
| --- | --- | --- | --- | --- |
| text 0 | 0.00031 | 0.00031 | 0.00082 | 0.00031 |
| text 1 | 0.00216 | 0.00127 | 0.00516 | 0.00181 |
| text 2 | 0.01576 | 0.01576 | 0.04217 | 0.01576 |
| text 3 | 0.00559 | 0.00644 | 0.01375 | 0.00673 |
| text 4 | 0.01039 | 0.00836 | 0.02478 | 0.01013 |
| text 5 | 0.00113 | 0.00113 | 0.00158 | 0.00113 |
| images 0 | 0.00836 | 0.00786 | 0.01505 | 0.00827 |
| images 1 | 0.02713 | 0.01716 | 0.05049 | 0.02040 |
| images 2 | 0.00353 | 0.01259 | 0.02787 | 0.00847 |
| images 3 | 0.01295 | 0.01292 | 0.02877 | 0.01019 |
| images 4 (text only) | 0.01921 | 0.01921 | 0.03902 | 0.01921 |

Every cell of the default is within its bound (jobs `dsf3-default` for the default; `dsf3-arms`, `dsf3-arms2`
for the arms). The default's worst is inside the two arms' own range on 10 of 11 records and 0.00029 above the
larger arm on text 3 (0.00673 against 0.00644); the largest share of a bound used is 0.71 (text 5).

## The old records (for the record, not the gate)

The same rule on DSFAIL/DSF-2's records (arms in `dsf3-arms`; now the F32 branch's `bounds-f32.json` in
`m35-p1-clef-decision-gguf-q8-0/` and `m35-p1c-clef-images/`): Clef-Flash Q8_0 text case 1 default 0.00377
against bound 0.00866 (tile64 0.00238, ggml 0.00334); Clef Q4_K_M images case 0 default 0.00147 against
0.00260 (tile64 0.00087, ggml 0.00127). The other old cells are within as well (largest margin used: image
case 3, 0.01806 of 0.01895). llama.cpp's own distances stay printed.

## Amendment 1 (disclosed)

The first text set's ledger record (case 4) did not have llama.cpp's token count (1,578 against 1,558: decimal
and boolean JSON render differently), the same reason the old set leaves its ledger out of `kGgufCompared`.
It was replaced by an order list of ints and strings before any bound was written or the default ran on any
fresh record; its truths were regenerated (`dsf3-ref-flash2`).

## Amendment 2 (slice F35, 2026-12-17): the text truth corrected

Disclosed after the failure it answers: on M6 main the default arm's text 5 in {0,5} measured 0.00174
against 0.00158. The former `flash-q8_0-f32/` was llama.cpp's own Q8_0 pipeline (`-fa off`, F32 K/V), whose
products still quantize activations to q8_1: the gate measured agreement with llama.cpp's MMQ rounding
(RE-090, F35). It now holds the same Q8_0 weights dequantized exactly to F32 (`llama-quantize
--allow-requantize ... F32`, same image, F32 GGUF sha256 `75cfb8e1…`; raw `f32.json`, `f32np4.json`, own
spread 0). The rule, arms, cells and gate are unchanged; the bounds were re-derived from fresh arm runs
against the new truth (spark `m6-f35-arms2`) before the default ran against it (`m6-f35-full`). The text rows
of the table above are superseded by:

| text case | tile64 | ggml | bound = D + S | default | llama.cpp Q8_0 fa off / fa on |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.00025 | 0.00025 | 0.00049 | 0.00025 | 0.00016 / 0.00006 |
| 1 | 0.00128 | 0.00168 | 0.00335 | 0.00164 | 0.00196 / 0.00200 |
| 2 | 0.01516 | 0.01516 | 0.01880 | 0.01516 | 0.00910 / 0.02728 |
| 3 | 0.00911 | 0.00616 | 0.01605 | 0.00770 | 0.00536 / 0.00320 |
| 4 | 0.00740 | 0.00532 | 0.01792 | 0.00630 | 0.00695 / 0.00409 |
| 5 | 0.00073 | 0.00073 | 0.00136 | 0.00073 | 0.00184 / 0.00131 |

Five of six bounds tighten; text 3's grows from 0.01375 to 0.01605. The default's worst lies within the two
arms' range on every record (largest share of a bound 0.81, text 2). Text 3's worst cells (solo and {2,4,1,3},
0.00770) move only by composition: the default's other three cells are 0.00399, and the arms' cells span
0.0022-0.0091, so 0.0077 is inside the spread of our own equally accurate arms; llama.cpp's two arms are a
sample of two (0.0032, 0.0054). The image set's truth (`clef-q4_k_m-f32/`) is built the same way and is not
corrected here.

## Amendment 3 (M6 fix batch 12, slice F38, 2026-12-19): the image truth corrected

Scheduled by amendment 2's scope, before any run against the new truth: `clef-q4_k_m-f32/` now holds the same
Q4_K_M weights dequantized exactly to F32 (`llama-quantize --allow-requantize Clef-Q4_K_M.gguf Clef-F32.gguf
F32`, same image, F32 GGUF sha256 `1e8f1ed2…`; the repository's `mmproj-Clef-BF16.gguf`; `-fa off`, F32 K/V;
raw `f32.json`, `f32np4.json`; own spread 0; spark `m6-fb12-dq`, `m6-fb12-truth5`). The server read the 108 GB
file with `--load-mode dio` and `-c 4096` (`-np 4`: 8192) to fit one Spark, which changes no arithmetic. Rule,
arms, cells and gate are unchanged; the bounds were re-derived from fresh arm runs against it (spark
`m6-fb12-arms`) and written before the default ran against it (`m6-fb12-gate`). The image rows above are
superseded by:

| image case | tile64 | ggml | bound = D + S | default | llama.cpp Q4_K_M fa off / fa on |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.00169 | 0.00244 | 0.00493 | 0.00133 | 0.00449 / 0.00759 |
| 1 | 0.03004 | 0.00951 | 0.05079 | 0.01599 | 0.02962 / 0.00845 |
| 2 | 0.00273 | 0.00440 | 0.00714 | **0.01003** | 0.00407 / 0.01722 |
| 3 | 0.01945 | 0.01878 | 0.02463 | 0.01979 | 0.02436 / 0.03355 |
| 4 | 0.00956 | 0.00956 | 0.01946 | 0.00956 | 0.00571 / 0.00970 |

Four bounds tighten (image 1's grows from 0.05049 to 0.05079). **Image 2 fails:** the default arm is 0.01003
from the truth in every cell (solo and all four batches), farther than both comparison arms (0.00273,
0.00440) though nearer than llama.cpp's flash-attention answer (0.01722). Against the former truth the same
answers were 0.01197, within its 0.02787: the old truth's q8_1 rounding hid the gap. The gate stays failing
and the case open (M6 schedule); no bound was widened.

The old records' F32 truths were built the same way and are corrected alike (same jobs; the Clef-Flash
Q8_0 text truth from `Clef-Flash-F32.gguf`, `m6-fb12-truth2`): `m35-p1-clef-decision-gguf-q8-0/f32/`,
`m35-p1c-clef-images/clef-q4_k_m-f32/` and `m35-p1-clef-decision-clef-gguf-q4-k-m/f32/`, each `bounds-f32.json`
re-derived by this rule from the same arm runs before the default ran. The last replaces slice G4's
max(D_main, |L - T|) + s_T, whose D_main came from the judged code path itself. Their gate (the F32 branch,
taken only where an answer leaves its llama.cpp bound) passes, and the default is within the new F32 bound
on every case of all three:

| set | default / bound per case |
| --- | --- |
| Clef-Flash Q8_0 text (0, 1, 2, 3, 5) | 0.00235/0.00429, 0.00577/0.00855, 0.00091/0.00187, 0.01825/0.02973, 0.00006/0.00016 |
| Clef Q4_K_M text (0, 1, 2, 3, 5) | 0.00119/0.00180, 0.00339/0.01199, 0.00529/0.00785, 0.00344/0.00519, 0.00013/0.00033 |
| Clef Q4_K_M images (0-4) | 0.00009/0.00100, 0.00019/0.00052, 0.00058/0.00181, 0.01703/0.01896, 0.01490/0.02167 |

## F74 (M6, 2026-12-19): image 2's miss is rounding amplification, not the tile

Not an amendment: the rule, truths and bounds are unchanged, and the gate still fails. M6 slice F74 diffed
the default D256 tile (64 x 32, `K256w`) per operation on image 2 (885 tokens, three images) with a temporary
diagnostic that stayed out of the tree. For each masked FA2 prefill node it ran both D256 tiles on the node's
real inputs into private outputs and computed an FP64 reference of the same operation (same F16 K/V and mask;
Q in F32, and Q rounded to F16 as both tiles round it). It could also replace the node's output with that
reference, optionally with seeded relative Gaussian noise. Spark jobs `m6-f74-shadow2` and `m6-f74-noise`
ran on main `999a6d8f`. The default arm reproduced 0.01003 in every cell.

- **Per op, the default tile is the more accurate one.** Clef's 16 full-attention layers (24 heads, 4 KV
  heads, D256, 885 rows over 1,024 cells, causal ring mask, F32 output) ran in 10 forwards, 160 node
  evaluations. Against the F16-Q reference, the 64 x 32 tile's NMSE is 0.92-0.97x the 64 x 64 tile's in all
  160 (both tiles 1.2e-9 to 3.5e-9). Against the F32-Q reference it is 0.979-0.9996x (2.6e-9 to 1.4e-7: the Q rounding
  both tiles share dominates). Max absolute errors are equal. Per (row, head) vector, the 64 x 32 tile's
  error is over 4x the 64 x 64 tile's on 22-471 vectors a node, the reverse on 254-757.
- **Exact attention lands no closer.** With every one of those nodes replaced by its FP64 result, image 2
  (each cell) is 0.01090 from the truth with F32 Q and 0.00432 with F16 Q. The most exact attention our
  F16 K/V allows is farther than the default (0.01003).
- **The record's spread at rounding level exceeds the bound.** The F16-Q exact result was perturbed by
  unbiased relative noise below the tiles' own error: relative 1.4e-5 (NMSE about 2e-10, a tenth of either
  tile's) and 4.5e-5 (about 2e-9, the tiles' level), six seeds each. Image 2 lands 0.0038-0.0113
  (0.00573, 0.00378, 0.01135, 0.00860, 0.00680, 0.00441) and 0.0023-0.0090 (0.00517, 0.00433, 0.00898,
  0.00463, 0.00574, 0.00233) from the truth. The moving option is the count question's "one" (truth
  0.80375; default 0.79372, F32-Q exact 0.79285, F16-Q exact 0.80564).

So the default does not lose accuracy on this record. Equally accurate attention lands anywhere in at least
0.0023-0.0113, and the two comparison arms sampled 0.0027-0.0044 of that range, so their D + S (0.00714)
under-samples it here. Re-deriving or re-gating the bound is the owner's decision; this slice changed neither.

## F74b (M6 fix batch 13, owner ruling 2026-12-19): closer to the truth than llama.cpp passes

Owner ruling, not a bound change: the fresh gates apply AGENTS.md rule 11's "closer to truth than the
reference passes". A fresh cell outside its DSF-3 bound passes when its distance from the F32 truth is no
larger than llama.cpp's own distance from that truth on that record (the `llama_dL` each `DSF3-RECORD` line
prints), as the older Clef gates' `PassesQuality` already does. The DSF-3 bound stays the first test and
`bounds-spread.json` is unchanged. `RunFresh` (both fresh tests) prints one `DSF3-PASS` line per cell naming
which way it passed. Spark job `m6-fb13-gpu` (spark, the fix-batch tree on main `3760f43a`): both pass.
Every Clef-Flash Q8_0 text cell is within its bound. Image 2 (0.01003 in all five of its cells, bound 0.00714)
passes the second way, against llama.cpp's 0.01722 from the same truth. Every other image cell is within
its bound.
