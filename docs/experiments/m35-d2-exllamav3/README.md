<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D2: ExLlamaV3 v1.6.6

Slice D2 of M3.5 (2026-11-07) moves the source lock's ExLlamaV3 from
`6b84a21b` (v1.5.1 plus one) to the v1.6.6 release, `bd1f5191`, and makes
the v1.6.6 reference image (`llmp-exl3-reference:20261103`) the EXL3
engine's D-085 comparator. Product dependencies track their latest
releases and are gated on quality (owner, 2026-11-07, D-121).

Every governed job prints its bounds file's SHA-256 first. The first
round's file grew by appends only; each version that governed a run is kept
as it was, and each later one equals the earlier plus the appended entries
(the review rebuilt every one from the landed file by removing them):

| File | SHA-256 | Registered | Governed |
| --- | --- | --- | --- |
| [bounds-1-registered.json](bounds-1-registered.json) | `58ce17a2…` | before any native run | `d2-tile1` (calibration) |
| [bounds-2-tile-gate.json](bounds-2-tile-gate.json) | `29a89ee4…` | adds the per-case bound and run 1's result | `d2-tile2`, `d2-ref` |
| [bounds-3-quality.json](bounds-3-quality.json) | `b12387f0…` | adds `row_tile_quality` | `d2-native`/`2`/`3`, `d2-ref2` |
| [bounds.json](bounds.json) | `300ccc47…` | adds `serving_speed.rerun` | `d2-native4`/`5`, `d2-nc-ab` |
| [bounds-r2.json](bounds-r2.json) | `5d49e36c…` | the review round, before any `d2r-*` job | every `d2r-*` job but the tile gate |
| [bounds-r2-tile-gate.json](bounds-r2-tile-gate.json) | `1ae618a2…` | adds the v2 per-case bound and run 1's result | `d2r-tile2` |

## What changed

- **The lock and patches.** The archive (`sha256:20e6670c…`, 9,489,568
  bytes) was downloaded twice with the same hash, and its 1,010 files equal
  a clone at the tag. `archive.keep` gains `arch.cuh` and
  `ptx_portable.cuh`. All eight patches apply on v1.6.6 with no fuzz:
  - 0001 strips `util.cuh`'s error checks again; at v1.6.6 they raise a
    Torch error and pull in `<c10/util/Exception.h>`, which 0001 now removes
    too. The four `register` specifiers remain upstream and are dropped.
  - 0003's three files conflicted textually, but every upstream change to
    them since `6b84a21` is inside the ATen host wrappers 0003 removes, so
    the reduced kernel text is unchanged (the patched files' added lines
    are identical at both pins).
  - 0002 and 0004 to 0007 apply as they were; 0008 (new) updates the build's
    comments for the seven-shape table.
  - `tools/tests/test_sources.py` follows includes outside `USE_ROCM`
    branches only, accepting exactly the two ROCm headers upstream names
    there (not kept), and checks that the build never defines `USE_ROCM`.
- **The shape table.** v1.6.6's GEMM table has seven shapes: the 16-row
  shapes 1 to 4 and 32-, 48- and 64-row shapes 5 to 7 (32 × 128 split-K
  tiles, 512 threads), whose rows share each decoded weight fragment
  (upstream `3bbc777`). The compilation units instantiate all seven for
  every compiled rate (27 variants × 7 shapes × GEMM and multi-GEMM × FP16
  and FP32). `validate.h` follows (`kShapes = 7`, `kTileM`).
- **Using the row tiles.** `DefaultGemmPlan` takes `row_tiles`. Without
  it the plan is the earlier one: 16-row shapes only, the same at every row
  count, so the plain packed GEMM and multi-GEMM stay row-invariant (D-092;
  `ComponentRunnerExl3Gpu.Exl3MatMulIdRoutedMoEMatchesReferenceAndMeasuresThroughput`
  checks it). With it, past 16 rows the plan may take shapes 5 to 7 (a
  tile only past half its rows, as upstream's `exl3_gemm_shape_compat`),
  choosing the fewest passes times the split-K work a pass. That grid
  depends on the row count, and so does a row's split-K summation order.
  The production (device) source therefore declares `.row_tiles`
  companions of the packed GEMM and multi-GEMM for 17 to 144 rows
  (upstream's packed range), above the plain declarations in priority and
  not row-invariant; D-092's exact verify plans keep the plain ones. Routed
  MoE products plan one row a slot and are unchanged. With Qwen2's dense
  policy (at most 16 decode rows) the tiles serve prompts of 17 to 144
  tokens today, and wider decode or verify batches as policies grow.

## Results

All on `spark` (GB10, sm_121, SDK `aarch64-8486b6bf58a61039`).

### Unchanged kernels (`d2-sass3`)

`cuobjdump -sass` (CUDA 13.0's) of `libllmp_exl3_cuda.a` in the previous
build (`~/src/llmp`, tree `ef8ff068`) and the v1.6.6 build (tree
`a614797d`), per function, addresses and column alignment stripped:

| | Functions |
| --- | ---: |
| In the previous build | 555 |
| Identical text and encodings in the v1.6.6 build | 339 |
| Different | 216 |
| New (shapes 5 to 7) | 324 |

The 339 are every GEMM kernel at shapes 1 to 4 (216) and every GEMV,
reconstruction, Hadamard and add instance (123). The 216 that differ are
exactly the multi-GEMM kernels at shapes 1 to 4, whose only source change
is upstream's guard of the idle slots' `had_src_list` read. Across all 216
(`d2r-sass`, [sass_compare.py](sass_compare.py) `--details`), every
function keeps its instruction count, and the changed instructions (10 to
92 lines a function, six patterns) are integer address, predicate and
table-load instructions only (`IMAD*`, `ISETP*`, `LDG.E*.CONSTANT`, `LDC*`,
`IADD`, `MOV`, `LDG.E`). No floating-point, tensor-core, shared-memory or
store instruction changes. So every product the previous
build ran outside the multi-GEMM runs bit-identical code, and its quality
and speed carry over; the multi-GEMM's arithmetic is unchanged (the guard
changes only which address an idle slot computes).

### Row tiles

**First screen** (`d2-tile1` calibration, `d2-tile2` gate under
`bounds-2-tile-gate.json`): MCG, 3inst and mul1 at K 2, 3, 4, 5, 6 and 8,
F32 output, the GEMM only, rows 16 to 144: 378 cases past 16 rows at 0.482×
the old plan's time (geometric mean, worst 0.661×). Its per-case bound
(1.386, twice the p95 batch spread) was loose, and its cost grid stopped at
its floor, so it showed only that counting passes alike was no worse than a
fitted cost. The review asked for the rest of the classes.

**Second screen** (`d2r-tile1` calibration, `d2r-tile2` gate under
[bounds-r2-tile-gate.json](bounds-r2-tile-gate.json), binary
`ba8c5201…`). All 27 compiled variants (integer K 1 to 8 of MCG, 3inst and
mul1, half-bit mul1 K 1.5/2.5/3.5), F32 and F16 output, three matrices,
rows 16, 17, 24, 32, 33, 40, 48, 49, 64, 65, 80, 96, 112, 128 and 144, the
GEMM and (896 × 4864) the multi-GEMM: 3,240 cases. Every shape's output is
bounded against shape 1's (2^-7 relative RMS; worst 5.7e-4), and an A/A arm
times the old plan twice, interleaved. Calibration: the A/A p95 is 4.86%, so
the per-case bound is 1.097; no fitted per-tile cost on a 500 to 4000 per
mille grid beats counting passes alike (both 0.4615), so `RowTileCost`
stays out. Gate:

| Kind | Cases past 16 rows | Selected / old, geometric mean | Range |
| --- | ---: | ---: | --- |
| GEMM | 2,268 | 0.458 | 0.259 to 0.680 |
| Multi-GEMM | 756 | 0.471 | 0.367 to 0.667 |

No case is over the bound, and at 16 rows the selection equals the old
plan in every case. By codebook the class means are 0.43 to 0.50 (GEMM) and
0.41 to 0.52 (multi-GEMM). By rows:

| Rows | GEMM | Multi-GEMM |
| ---: | ---: | ---: |
| 17 | 0.532 | 0.531 |
| 24 | 0.541 | 0.546 |
| 32 | 0.546 | 0.552 |
| 33 | 0.423 | 0.443 |
| 40 | 0.426 | 0.446 |
| 48 | 0.436 | 0.464 |
| 49 | 0.416 | 0.430 |
| 64 | 0.425 | 0.449 |
| 65 | 0.480 | 0.487 |
| 80 | 0.488 | 0.495 |
| 96 | 0.425 | 0.436 |
| 112 | 0.461 | 0.470 |
| 128 | 0.419 | 0.434 |
| 144 | 0.422 | 0.432 |

The old plan's kernels are SASS-identical to the previous build's (GEMM) or
differ only in integer addressing (multi-GEMM), so this same-binary
comparison stands for the previous build on the touched path. The
multi-GEMM companion holds, so it stays.

### Correctness

On the final tree (`d2r-*`, D2 runtime `74cb02b8…`, built by `d2r-build`):
- `d2r-cpu` (`-R 'EXL3|Exl3|exl3|DenseDecoder|DensePromptPublication|ComponentsQwen2|RoutedComponent' -LE 'gpu|models|timing'`): 56/56.
- `d2r-gpu` (same regex, `-L 'gpu|models'`): 88/89. The failure was the
  new companion test's own query (no output operand; a row-invariant query
  past 128 rows has no packed candidate by design); fixed, and `d2r-gpu2`
  reran the selected and trellis suites: 27/27. The 89 include both fixtures'
  `DenseDecoderServingGpu`, `DensePromptPublicationGpu`,
  `ComponentsQwen2Models` and `RoutedComponentGpu`, the suites the first
  round's `-R Exl3` missed; the review also ran them on the first round's
  final tree (`d2-review-serving` 7/7, `d2-review-serving2` 2/2, 16 gtest
  cases).
- The trellis tests run every tile past 16 rows for the GEMM and the
  multi-GEMM: every codebook and rate class (MCG K 1 to 8, 3inst and mul1
  K 1 to 8, half-bit mul1) at 17, 40, 64 and 144 rows (products) and 40, 96
  and 144 rows (multi-GEMM), and both fixtures at 40/96/145/1,024 rows
  (products) and 40/96/144 (gate and up), against an F64 product of the CPU
  reference's decoded weights within the unchanged bounds (2^-8 relative
  RMS, 2^-5 largest).
- `Exl3SelectedTest.RowTileCompanionsAreNotRowInvariantAndCoverOnlyPastSixteenRows`
  ranks candidates as the planner does (`Candidates()`): the companion is
  first at 17 to 144 rows and absent at 16, 145 and for every row-invariant
  query. Its device range equals the plain declaration's.
- `ComponentRunnerExl3Gpu.Exl3MatMulIdRoutedMoEMatchesReferenceAndMeasuresThroughput`
  (row invariance of the plain declarations at 1 to 128 rows) passes.
- Workstation RTX 3080 Ti (sm_86, `gpu-discrete`, under `hostlock`, full
  native build of the final tree): 24/24 (the same regex), before the
  companion test's fix; `Exl3SelectedTest` 7/7 after it.
- `tools/tests/test_sources.py` `ExllamaV3Component`: 9/9; it now also
  checks that no llmpalooza CMake file defines `USE_ROCM`.

### Quality against ExLlamaV3 v1.6.6 (`d2r-refscore`, `d2r-quality`)

The 802 held-out targets (passage 100004) scored teacher-forced by
ExLlamaV3 v1.6.6 itself ([ref_score.py](ref_score.py): one
`Model.forward`, `flash_attn_nc`, float64 log-softmax, the native score's
803 token IDs) as the truth, against the final D2 runtime at
`prefill_chunk = 128` (every chunk on the row tiles) and the pre-D2 runtime
(`d2-native3`'s scores). Bounds in `bounds-r2.json`, registered first:

| Rate | Truth mean NLL | pre-D2: mean NLL, paired mean / max abs | D2: mean NLL, paired mean / max abs | Bound on D2's paired mean |
| --- | ---: | --- | --- | ---: |
| 4.0 | 4.678965 | 4.679143, 0.00421 / 0.021 | 4.678848, 0.00455 / 0.061 | 0.00563 |
| 4.5 | 4.693908 | 4.693889, 0.00419 / 0.023 | 4.694010, 0.00482 / 0.057 | 0.00561 |

Both pass. D2's scores are bit-identical to `d2-native3`'s (runtime
`385ea790…`): the later identity digest changed no arithmetic. Model-level
evidence covers MCG only (the two fixtures); 3inst, mul1 and half-bit
mul1 have the kernel-level F64 evidence above.

### Reference screen (`d2-ref2`)

ExLlamaV3 v1.6.6 (`llmp-exl3-reference:20261103`), resident-ID Generator
API, partial prefix reuse disabled, through [exl3_screen.py](exl3_screen.py)
(u7e's screen with the chat template rendered by jinja2, since the image
holds no transformers). Wall tok/s of the two measured passes:

| Rate | C1 | C2 | C4 |
| --- | --- | --- | --- |
| 4.0 | 46.0, 247.3 | 404.1, 418.4 | 648.8, 643.7 |
| 4.5 | 46.0, 241.4 | 382.9, 404.0 | 630.1, 628.7 |

The first C1 pass carries the reference's first-shape delay, as at
`6b84a21`. Prompt identity (`d2r-hfids3`, [hf_prompt_ids.py](hf_prompt_ids.py) in
`llmp-hf-reference:20261103`, [prompt_identity.py](prompt_identity.py)):
all 21 prompts' `input_sha256` at both rates equal the SHA-256 of
transformers' `apply_chat_template` IDs, so the jinja2 rendering is
token-identical. The u7e prompts' raw outputs are gone, so equality with
u7e's arm is shown only by the shared corpus, indices and token counts.

### Serving speed against the previous build

Matched ABBA blocks (`native_screen.py` here: u7e's 32-token C1/C2/C4
workload, accepting the 21-token chat header both arms now reuse from the
prefix cache), pre-D2 runtime `047b9961…` (main `41d62a54`) against D2.

- `d2-native4` (D2 runtime `385ea790…`, 4 blocks a rate): 4.0 CONTINUE,
  every mean within +0.0% to +2.3% slower; 4.5 **FAIL** on C4 prefill
  (+2.66%, upper +3.95%) and C4 wall (+2.22%, upper +3.07%).
- Diagnosis. The device work of this workload is SASS-identical (decode
  rows ≤ 4 take the GEMV, prompts of 415 to 668 rows the reconstruction
  path or the plain packed GEMM, never a row tile). `d2-nc-ab` (D2 without
  the `.row_tiles` declarations, runtime `a9abb403…`) was within +0.65%
  everywhere. Both D2 runtimes planned 5 to 7% slower (44 plans a run,
  about 1.0 s against 1.09 s, `runtime.log`): a declaration's identity is
  hashed at every lowering, and its variant text listed every co-resident
  count, 756 of them with seven shapes (432 before), on every one of the
  three to five more declarations. The device source now enters each count
  list as one SHA-256 instead (`selected_source.cc`).
- `d2-native5` (D2 runtime `9565a3c0…`, with the digest, 4 blocks a rate):

  | Rate | Metric | C1 | C2 | C4 |
  | --- | --- | --- | --- | --- |
  | 4.0 | decode tok/s, change (upper) | −0.34% (+0.93%) PASS | −2.19% (+0.51%) PASS | −2.08% (+0.48%) PASS |
  | 4.0 | prefill s | −1.17% (+1.27%) | −2.55% (+1.28%) | −2.57% (−0.86%) PASS |
  | 4.0 | wall tok/s | −0.90% (+1.17%) | −2.51% (+0.99%) PASS | −2.45% (−0.83%) PASS |
  | 4.5 | decode tok/s | −0.04% (+0.76%) PASS | −0.02% (+8.32%) | −0.18% (+4.40%) |
  | 4.5 | prefill s | −0.15% (+4.48%) | −1.01% (+2.92%) | −1.07% (+2.15%) |
  | 4.5 | wall tok/s | −0.28% (+2.96%) | −0.83% (+2.86%) | −0.91% (+2.23%) |

  A negative change is faster. No metric fails; every mean is at or below
  the previous build's. The unmarked cells are CONTINUE: four blocks did
  not bring their upper bounds under 1%, so the matched 1% rule is not
  proven there, only not violated. Planning now takes about 1.00 s a run
  against the previous build's 1.03 s.

- `d2r-native2` (the review round's rerun on the final D2 runtime `74cb02b8…`
  against a fresh build of main `41d62a54`, runtime `fd89ab45…` (the first
  round's `047b9961…` build of the same source was deleted; build IDs differ), [run_native_ab.sh](run_native_ab.sh), bounds `bounds-r2.json`):
  speed_gate's verdict after each block from the fourth. Both rates ran to
  the qwen25 family's six-block maximum, where the protocol resolves every
  open cell (the eight blocks the review allowed are past it):

  | Rate | Metric | C1 | C2 | C4 |
  | --- | --- | --- | --- | --- |
  | 4.0 | decode tok/s, change (upper) | −0.12% (+0.79%) PASS | −0.35% (+1.33%) NOT PASSED | +0.46% (+2.36%) NOT PASSED |
  | 4.0 | prefill s | −0.87% (+2.33%) NOT PASSED | −0.90% (+0.23%) PASS | −2.30% (−1.26%) PASS |
  | 4.0 | wall tok/s | −0.54% (+1.56%) NOT PASSED | −0.72% (+0.36%) PASS | −1.88% (−1.02%) PASS |
  | 4.5 | decode tok/s | −0.42% (+0.64%) PASS | +1.21% (+3.26%) NOT PASSED | −0.27% (+0.84%) PASS |
  | 4.5 | prefill s | −0.82% (+0.91%) PASS | −1.49% (+0.29%) PASS | −1.85% (+0.58%) PASS |
  | 4.5 | wall tok/s | −0.66% (+0.28%) PASS | −0.91% (+0.54%) PASS | −1.47% (+0.63%) PASS |

  No cell fails. Five cells end NOT PASSED: their upper bounds stay above 1%
  at six blocks (block-to-block sd 0.9% to 3.1%), with means from −0.87%
  to +1.21% (C2 decode at 4.5 is the one mean above +1%). The matched 1% rule
  is therefore not proven for those five cells; the case for accepting them
  is that this workload's device work is SASS-identical to the previous
  build's and never reaches a row tile, and that planning is now faster. No
  serving measurement exercises a row tile; their speed evidence is the
  kernel screen above.

### Against the reference (D-085)

D2's wall tok/s (4.0: 95.3 / 109.0 / 125.9; 4.5: 91.8 / 105.0 / 116.2 at
C1/C2/C4) against ExLlamaV3 v1.6.6's second measured pass (247.3 / 418.4 /
643.7 and 241.4 / 404.0 / 628.7) is 0.39× / 0.26× / 0.20× and 0.38× /
0.26× / 0.18×: **D-085's 0.90× rule fails**, as it did against the
earlier reference (u7e). The boundaries still differ (native includes
HTTP, chat rendering, tokenization and streaming; the reference times
resident token IDs through its Generator), so this is not a kernel ratio,
and D2 does not close the gap; it stays open as u7e recorded it.

## Failed and superseded jobs

- `d2-cpu1`: `Exl3ValidateTest.GemmPlansMustFitTheShapeAndBeCoresident`
  expected shape 5 to be out of range; with seven shapes it is legal, so the
  test now refuses `kShapes + 1` and accepts 5 and 7 (a change of the
  table, not of a bound).
- `d2-gpu1`: the routed-MoE row-invariance test failed when the plain plan
  could take row tiles; the tiles moved to their own declarations.
- `d2-sass`, `d2-sass2`: comparison-script bugs (container headers, then
  column alignment); `d2-sass3` and `d2r-sass` are the results.
- `d2-ref`: the v1.6.6 image has no transformers; `exl3_screen.py` here
  renders the template with jinja2 (`d2-ref2`).
- `d2-native`, `d2-native2`: driver errors (runtime path, priming
  session). `d2-native3`'s speed runs were invalid (both arms reuse the
  21-token chat header from the prefix cache; this directory's
  `native_screen.py` accepts it); its quality runs stand.
- `d2-native4` (failed C4 prefill at 4.5) led to the identity digest; see
  above. `d2-cvn` was killed once the cause was found.
- `d2-gpu3`: two expectation errors in tests this slice added, fixed.
- `d2r-native`, `d2r-hfids`, `d2r-hfids2`: killed to reorder the queue, and
  two script errors in `hf_prompt_ids.py`.
- `d2r-gpu`: the companion test's own query, fixed (above).

## Not run

- The `cpu` preset and the full shared `-LE 'models|timing'` set (the
  orchestrator's, on the merged tree).
- The final source differs from the measured runtime `74cb02b8…` only in a
  comment in `selected_source.cc` (the measured speed-ups); `d2r-final`
  rebuilt the runtime (`09001e8e…`) and passed the CPU set (56/56).
- Other EXL3 models (Muse Glimmer EXL3 is import-gated, not served): only
  the two Qwen2.5 fixtures serve.

## Reproduction

The scripts are in this directory: [sass_compare.py](sass_compare.py),
[tile_analyze.py](tile_analyze.py) (`v1-calibrate`, `v1-gate`, `calibrate`,
`gate`), [run_native_ab.sh](run_native_ab.sh), [run_quality.sh](run_quality.sh),
[run_reference.sh](run_reference.sh) with [ref_score.py](ref_score.py) and
[exl3_screen.py](exl3_screen.py), [hf_prompt_ids.py](hf_prompt_ids.py),
[prompt_identity.py](prompt_identity.py), [quality_vs_reference.py](quality_vs_reference.py)
and the node configurations under [configs/](configs/). Job logs on
`spark`: `d2-*` (first round) and `d2r-*` (review round); raw outputs under
`spark:~/scratch/m35-d2/`.
