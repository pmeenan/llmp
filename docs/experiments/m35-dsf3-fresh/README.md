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
