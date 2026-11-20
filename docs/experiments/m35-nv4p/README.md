<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# NV4P: declared-W4A4 NVFP4 prefill toward vLLM

Plan item: NVFP4 prefill parity (F10a/F11c's open "W4A4 NVFP4 prefill",
[plan.md](../../plan.md)). Pre-registration: [prereg.json](prereg.json).

## Same-day baseline (spark, 2026-11-19, main `5739f804`, refbuild `cb6d35d3d82c8c07`)

Qwen3.8-27B NVFP4 (`nvidia/Qwen3.8-27B-NVFP4@482ca0f3`, artifact `16271518…`), 8K prefill,
2 rounds alternated (`gate.sh`, `ARMS="main vllm" MODES=speed`): main 819.1 tok/s
(815.0-823.1), vLLM v0.33.0 3,220.4 (3,217.9-3,222.9): **0.254**, F17's 0.25 unchanged.

## Census (native under nsys, 8K, warm request; `../m35-fp8p/run.sh nsys-native`)

Busy 9,784 ms. The checkpoint is ModelOpt `MIXED_PRECISION`: only the MLP (and the head)
is NVFP4 W4A4; every attention and GDN linear (q/k/v/o, in_proj_qkv, in_proj_z,
out_proj) is ModelOpt per-tensor FP8 with a static `input_scale` (W8A8 declared), which
the importer described without `fp8_inputs`, so it ran W8A16 on the decode tiles:

| Class | ms | Note |
| --- | --- | --- |
| FP8 per-tensor linears, `TileKernel<Fp8ScaledSplit>` (W8A16) | 6,010 | the gap |
| NVFP4 W4A4 GEMMs (CUTLASS block-scaled) | 1,444 | gate/up 711, down 733 |
| `QuantizeDenseRows` (NVFP4 input quantization, 3 a layer) | 435 | gate and up quantize the same input |
| SwiGLU (`unary_gated_op_kernel`) | 469 | F32 out, re-read by down's quantization |
| residual adds | 275 | |
| GDN, attention, norms, other | ~1,150 | |

vLLM's eager census picked up its start-up segment only (its warm requests ran 4.23 s
under nsys); not used.

## Changes (this tree)

- **A. ModelOpt FP8 declares W8A8.** A ModelOpt FP8 module with its `input_scale` sets
  `fp8_inputs` at import; `Fp8GemmFits` takes one block a projection
  (`Fp8TensorScaled`) and `RunFp8Gemm` fills a 128 x 128 grid of the scale per call
  (`fp8::FillScaleGrid`), so FP8P's GEMM, XM4's fusions and XM1's shared quantization
  apply. The input is quantized per row and 128-value group (finer than the declared
  static scale). Needs a re-import and D-130's amendment (proposed here, accepted by the owner 2026-11-20).
- **B. Declared W4A4 in the decode module.** `llmp.decode.fp4_gemm` (plain),
  `fp4_glu_gemm` (built, bit-checked, not declared: see the operator screen), `fp4_gemm_add` (from 512 rows), `prepare_fp4_rows` /
  `prepared_fp4_gemm` (planner `shared_fp4_inputs`, XM1's matcher made generic) over
  scale atoms: `llmp.nvfp4.gemm.cutlass`'s quantization and CUTLASS configuration, bit for
  bit (fp4_gemm_gpu_test), outranking it past the policy's decode rows (16).

## Quality (A; Qwen3.8-27B NVFP4, new import `llmp import`, F17 bounds against vLLM v0.33.0)

`gate.sh native` + `compare` (job `nv4p-qual`, spark; the same prompts, bounds and reference
dumps as F17, bounds from vLLM's own geometry spread). Both pass; the BF16 truth re-gate the
decision tree names was not needed.

Scope: the quality and speed numbers here are Qwen3.8-27B NVFP4's (Llama 3.3 70B's logits are
unchanged). Muse Glimmer 30B NVFP4 (artifact `8d9bd2ca…`) is also ModelOpt `MIXED_PRECISION` with
per-tensor FP8 layers and takes W8A8 on its next re-import, but is not measured here and not
gated; its current artifact predates the D-130 amendment and still runs W8A16 (plan: NV4P-GLIM).

| Phase | targets | PPL delta | mean abs dNLL (bound) | hard mismatches (bound) | top-1 agreement |
| --- | --- | --- | --- | --- | --- |
| short | 1,023 | +0.175% (bound 2.0) | 0.1665 (0.200) | 35 (84) | 0.902 |
| depth | 9,215 | -0.253% (bound 2.0) | 0.1941 (0.253) | 415 (1,194) | 0.885 |

The job ran before the rebase onto main `3f19b3e4` (XM5's tile rules change which CUTLASS tile a
FP8 GEMM picks, not what it computes up to accumulation order); `nv4p-qual2` (spark, on the tree
rebased onto `3f19b3e4`, the GLU form still selected from 1,024 rows) repeats it and passes with
the same bounds: short 1,023 targets PPL +0.1750%, mean abs dNLL 0.1665, 35 hard mismatches; depth
9,215 targets PPL -0.2530%, mean abs dNLL 0.1941, 415 hard mismatches (the dumps differ from `nv4p-qual`'s, as the rebase's FP8 tile rules predict; the later
changes, the GLU form dropped and the residual form from 512 rows, were not re-dumped: every form is
bit-equal to its separate operations in `Fp4GemmTest`, so they move no bit).

## Speed (27B NVFP4, spark, 3 rounds alternated new/main/vLLM, cache dropped, job `nv4p-speed3`)

New = this tree with the re-imported artifact; main = refbuild `3f19b3e4` (`fded0b67ed1f46bf`)
with the old import; vLLM v0.33.0.

| Cell | new | main | vLLM | new/main | new/vLLM |
| --- | --- | --- | --- | --- | --- |
| 8K prefill tok/s | 1,711.3-1,723.6 | 823.9-830.0 | 3,134.3-3,218.8 | **2.08x** (disjoint) | 0.536 |
| C1 tok/s | 12.10-12.23 | 12.04-12.09 | 12.21-12.23 | 1.002 (within range) | 0.991 |
| C2 | 23.00-23.26 | 23.03-23.16 | 23.50-23.58 | 0.996 (within range) | 0.979 |
| C4 | 39.87-40.25 | 39.88-40.05 | 45.02-45.19 | 0.999 (within range) | 0.885 |

Final gate (`nv4p-final-a`, spark, `--gpu`, `ARMS='new main'`, `MODES='speed batch'`, 3 rounds
alternated, page cache dropped per arm, on the final tree against refbuild `9eb182ab` (`60a503bee6f47809`), with the new
import; `kFp4AddMinRows` = 512, GLU form not selected, long-K rule):

| Cell | new (min-median-max) | main | new/main |
| --- | --- | --- | --- |
| 8K prefill tok/s | 1,793.2-1,801.3-1,807.6 | 863.6-865.8-867.3 | **2.081x** (disjoint) |
| C1 tok/s | 11.90-11.92-11.94 | 11.88-11.91-11.91 | 1.001 |
| C2 | 22.77-22.77-22.80 | 22.82-22.83-22.90 | 0.997 (median 0.05 below main's minimum; main's range 0.08) |
| C4 | 39.50-39.69-39.69 | 39.68-39.72-39.73 | 0.999 (median above main's minimum) |

Pre-registered bounds (addendum `rerun_2026_11_20`): prefill >= 1.05x disjoint: met; no cell's
new median below main's minimum by more than main's range: met for C1, C2 and C4. (Main's
absolute level moved between runs, 824-830 in `nv4p-speed3` to 864-867 here, so compare ratios.)
Decode rows < 32 take neither change, so the decode cells of `nv4p-speed3` stand.

No decode cell is slower than main beyond main's own range (decode rows < 32 take neither
change). Prefill passes the 1.05x bar by a wide margin (the bound written in the pre-registration
before the run was >= 1.05x with disjoint ranges). The gap to vLLM at 8K prefill is now 0.536, from
0.254.

## Llama 3.3 70B NVFP4 (spark-b, artifact `75ad562e…`, B alone; `nv4p-ldump`, `nv4p-ldump2`, `nv4p-lspeed`)

Logit dumps (`gate.sh native`, the same prompts, new tree against the refbuild of `3f19b3e4`):
every record after the header is byte-identical (sha256 of the records): short at chunk 512
(1,024 records), depth at chunk 512 (9,216) and depth at chunk 2,048 (9,216, rows past the fused
forms' 1,024). Speed, 3 runs an arm alternated, page cache dropped (prefill and decode are the
median of repeats 2-3 of each run):

| Cell | new | main | new/main |
| --- | --- | --- | --- |
| 8K prefill tok/s | 710.9-723.6 | 662.3-697.4 | **1.047** (disjoint; medians 711.0 / 679.2) |
| 8K decode tok/s | 5.197-5.205 | 5.197-5.211 | 1.000 (overlap) |
| C1 | 5.404-5.504 (median 5.502; round 1 5.404) | 5.495-5.510 | 1.000 by medians; round 1 is 0.09 below main's minimum, the median is not |
| C2 | 10.590-10.665 | 10.636-10.645 | 1.000 (overlap) |
| C4 | 18.681-18.694 | 18.653-18.739 | 1.000 (overlap) |

(`nv4p-final-b`, spark-b, against refbuild `9eb182ab` (`60a503bee6f47809`), final tree; the earlier tree's `nv4p-lspeed`
measured 1.016.) Prefill is 1.047x with disjoint ranges: just under the 1.05x bar, so it lands
as a paper cut: the operators' own parts are above 1.05x with disjoint ranges (`fp4_gemm_add` 1.33-1.36x
from 512 rows, prepared q+k+v 1.24-1.55x at prefill rows) and no end-to-end cell is below main's
range by the pre-registered rule (new median >= main's minimum less main's range for every cell).

## Operator screen of the fused forms (`nv4p-scr2`, spark-b, `--gpu`)

`llmp_decode_templates --case fp4_fused` (spark-native build `nv4p-b6`, source with identical weight
copies; 64 reps x 7 batches per cell) chains the separate operations against each fused form on
Qwen3.8-27B's and Llama 3.3 70B's down (K 17,408 / 28,672) and o projections at 64-8,192 rows.
Every cell's bit check passed (relative RMS 0, tolerance 1e-6). Ratios are separate/fused (above
1 the fused form wins); ranges are the cell's low-high over the batches, "disjoint" when they
do not overlap:

| Form | Shape | 64 | 128 | 256 | 512 | 1,024 | 2,048 | 4,096 | 8,192 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fp4_gemm_add` vs GEMM + `ggml.add` | 27B o_proj | 0.55 | 0.59 | 0.85 | 1.26 | 1.43 | 1.39 | 1.25 | 1.40 |
| `fp4_gemm_add` | 70B o_proj | 1.18 | 1.03 | 1.11 | 1.32 | 1.38 | 1.30 | 1.13 | 1.37 |
| `fp4_glu_gemm` (residual) vs GLU + GEMM + add | 27B down | 1.09 | 1.16 | 0.87 | 0.99~ | 0.96 | 0.92 | 0.93 | 0.91 |
| `fp4_glu_gemm` (residual) | 70B down | 1.09 | 1.08 | 0.93 | 1.05 | 0.98 | 0.95 | 0.96 | 0.94 |
| `fp4_gemm` vs `llmp.nvfp4.gemm.cutlass` | 27B down | 1.19 | 1.10 | 1.07 | 0.98~ | 0.89 | 0.89 | 0.91 | 0.84 |
| `fp4_gemm` | 70B down | 1.14 | 1.06 | 0.98~ | 0.98~ | 0.95 | 0.88 | 0.93 | 0.86 |
| `fp4_gemm` | 27B o_proj | 0.76 | 0.80 | 0.92 | 1.05~ | 1.02~ | 1.02~ | 1.09 | 1.02 |
| `fp4_gemm` | 70B o_proj | 1.22 | 1.09 | 1.00~ | 1.03 | 1.03 | 0.97 | 1.05 | 1.03 |
| `fp4_gemm` | 70B q_proj | 1.23 | 1.13 | 1.00~ | 1.04 | 1.01 | 1.00~ | 1.11 | 1.02~ |
| `fp4_gemm` | 27B gate_proj | 1.13 | 1.02~ | 1.01~ | 1.02 | 1.01~ | 1.00~ | 1.05 | 1.00~ |

(`~`: the ranges overlap.)

Outcome (rules written in the pre-registration, B: "raise the constant to the row from which it
wins, or drop that form"):

- `fp4_gemm_add` wins from 512 rows on both shapes, every row from there (1.13-1.43x, disjoint):
  `kFp4AddMinRows` = 512 (was 1,024 before the screen, unmeasured). At 256 rows the 27B o_proj loses
  (0.85x), and at 64-128 both lose or tie.
- `fp4_glu_gemm` loses from 256 rows up on both down projections (0.87-0.99x; 1.05x at 70B 512 rows
  only) and wins only at 64 and 128 rows (1.08-1.16x), which no
  plan reaches through a GLU product of a prefill chunk: no row count from which it wins, so the
  form is dropped from selection (built and bit-checked in `fp4_gemm_gpu_test`, not declared; the
  planner's separate GLU and GEMM run).
- The plain `fp4_gemm` rows of this table were measured by a harness that favoured the CUTLASS arm
  (its one weight copy stayed in L2 for a 16 MB o_proj; the plain arm of the down projections read
  an all-zero buffer, and its bit check compared one output with itself). The rerun below replaces
  them.

Superseded by `nv4p-final-b` above. Earlier rerun (`nv4p-lspeed2`, spark-b, 3 runs an arm alternated, cache dropped; GLU form not
selected, residual form from 512 rows): 8K prefill new 708.8-713.0 tok/s against main 666.5-672.3
(**1.063x**, disjoint; was 1.016x with the GLU form from 1,024 rows); 8K decode 5.231-5.238 against
5.229-5.248 (0.997, overlap). C1/C2/C4 take no changed form (rows < 32) and were not rerun.

## Plain-GEMM parity (2026-11-20; rebased onto main `9eb182ab`)

The plain `fp4_gemm` is meant to be `llmp.nvfp4.gemm.cutlass`'s arithmetic, so its losses in the
screen above were debugged against what that GEMM launches (`--case fp4_parts`, `nv4p-parts`, spark:
both units' CUTLASS GEMMs over the same quantized rows, alpha and weight copies, and the decode
unit's quantization alone).

- **Harness.** Fixed as noted above: both plain arms read the same input and rotate the same two
  weight copies (one plan a copy for the CUTLASS arm), and the outputs are compared (relative RMS 0
  in every cell). This alone removed the o_proj losses.
- **GEMM.** `fp4_gemm.cu` ran its plain form with a float source operand at beta 0 (not read, but
  three C stages in the epilogue's shared memory). The plain and prepared forms now run
  `nvfp4_cutlass.cu`'s configuration exactly (ElementC void; the persistent scheduler that void
  selects named explicitly, so that the device symbol differs, RE-085); the residual form keeps the
  float source. With the same rows the two units' GEMMs tie at every measured cell (0.98-1.05x,
  ranges overlapping).
- **Quantization.** The remaining gap was the input quantization, which the port read four values a
  thread a load in the row-max pass: at K 17,408 it ran 0.77-0.92x the GEMM's time from 1,024 rows
  to what the incumbent's `QuantizeDenseRows` takes. It now reads as `BlockAmax` does (one value a
  load, through the read-only path; max is order-free, so the same bits): K 17,408 at 8,192 rows
  6.49 to 5.36 ms, K 28,672 12.5 to 10.2 ms. Still slower than the incumbent's at those K, so:
- **Policy (measured, by shape).** The forms that quantize their own input (`fp4_gemm`,
  `fp4_gemm_add`) give way to `llmp.nvfp4.gemm.cutlass` at an input row of 16,384 values or more
  from 256 rows (`implementations.cc` `kFp4LongK`, `kFp4LongKRows`;
  `Fp4GemmTest.LongInputsFromRowsGiveWayToTheGgmlGemm`). The prepared form is not limited (one
  quantization for sibling products; no sibling set has such K in these models).

Final screen (`nv4p-final-b` steps 1-2, spark-b, `--gpu`, 7 ABBA batches of 64 launches a cell,
rows 4 to 8,192; ratio = incumbent / candidate, `~` ranges overlap; every cell's outputs equal):

| Form vs incumbent | Shape | 4-128 | 256 | 512 | 1,024 | 2,048 | 4,096 | 8,192 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fp4_gemm` vs CUTLASS | 27B down K 17,408 | 1.07-1.17 | 1.02~ | 0.96 | 0.94 | 0.93 | 0.96 | 0.95 |
| `fp4_gemm` | 70B down K 28,672 | 1.05-1.11 | 0.95 | 1.02~ | 0.96 | 0.94 | 0.98 | 0.94 |
| `fp4_gemm` | K 5,120-8,192 (27B o, gate; 70B o, q) | 1.01-1.19 | 0.96~-1.02 | 1.01~-1.04 | 1.00~-1.02 | 1.00~-1.01~ | 0.99~-1.07 | 1.00~-1.03~ |
| `fp4_gemm_add` vs GEMM + `ggml.add` | 27B o_proj | 1.04-1.18 | 0.84 | 1.36 | 1.37 | 1.42 | 1.15 | 1.40 |
| `fp4_gemm_add` | 70B o_proj | 1.00~-1.11 | 1.04 | 1.33 | 1.36 | 1.35 | 1.12 | 1.35 |
| prepare + prepared vs each CUTLASS | 27B gate+up | 1.04-1.07 | 1.04 | 1.07 | 1.09 | 1.08 | 1.07 | 1.08 |
| prepared | 70B q+k+v | 1.09-1.15 | 1.11 | 1.24 | 1.55 | 1.51 | 1.31 | 1.50 |
| prepared | 70B gate+up | 1.02-1.05 | 1.03 | 1.06 | 1.06 | 1.06 | see below | 1.06 |

The long-K `fp4_gemm` cells below 1 (from 256 rows) are exactly the rule's region, where the plan now
runs the incumbent; `fp4_gemm_add` stays from 512 rows (`kFp4AddMinRows`, unchanged: 0.84x at 256 on
the 27B o_proj). The 70B gate+up cell at 4,096 rows (no tile swizzle below 4,097 rows, N 28,672) is
bimodal between processes in every arm's GEMM: `nv4p-scr3` measured prepared 1.12x and each
`fp4_gemm` 0.95x, the earlier final screen prepared 0.90x and each `fp4_gemm` 0.99x. Three separate
processes (`nv4p-r4096`, spark-b, `--gpu`, `--case fp4_shared --only llama70.gate --rows 4096`,
7 batches each; incumbent / candidate): prepared 1.099x, 1.011x, 1.082x; each `fp4_gemm` 1.058x,
0.982x, 1.089x (incumbent 24,311 / 23,308 / 24,951 us per two products). Even the incumbent moves 7%
between processes at this cell, so it is a cell where no form's ratio is stable; the prepared form
was at least as fast as each CUTLASS GEMM in all three, `fp4_gemm` in two of three (the third within
2%), and the end-to-end 70B prefill (above) is the deciding measure.

## Checks

- spark-b `nv4p-t9` (spark-native, before the first rebase, `-R "Fp4Gemm|Fp8|Planner|Selected|
  ImportQuantization|Nvfp4|Ir"`): 422/422 passed, none skipped. `Fp4GemmTest.*`: the plain,
  residual and prepared forms memcmp-equal to `llmp.nvfp4.gemm.cutlass`, the GLU form equal to
  GGML's GLU then the GEMM, the per-tensor FP8 weight equal to its block-grid form.
- Shared `-LE 'models|timing'` set, spark-b, spark-native (`--shared --mem 48G`): `nv4p-shared`
  (pre-rebase tree) failed `DecodeGpuTest.DeclarationsBindAndSelect` (the declaration count and
  capability expectations did not know the W4A4 forms: fixed in the test); `nv4p-shared3`
  (rebased on `d9d91f90`, row constants changed) failed
  `DecodeSelectedProducts.DeclaresAllAffineImplementations` (same, the GLU form no longer declared:
  fixed); `nv4p-shared4` on the final tree: **5,129 of 5,129 passed**; not passed-as-run:
  `MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg` (Skipped with -V: "the media module decodes
  these", the build has it) and three Disabled timing tests. `nv4p-fix1` (spark, `DecodeGpuTest`,
  51/51) ran the first fix.
- `models` tests (final tree minus the test-file edits, whose binaries the runs use): `nv4p-m4`
  (spark, `--gpu-functional --mem 60G`, `-L models -LE models-large -R 'Qwen38|[Nn]vfp4|NVFP4'`):
  20/20 passed, none skipped; `nv4p-m5` (spark, `--gpu`, `models-large`, the same regex: the ten
  `Qwen38*Gpu` and `ComponentRunnerQwen38Gpu` cases): 10/10 passed (`.others` runs zero tests, a
  placeholder); `nv4p-m6` (spark-b, `--gpu-functional --mem 70G`, `-L models -R 'Llama|Scout|
  [Nn]vfp4|NVFP4|Dense(Prompt|Decoder|Plans)'`; there is no Llama NVFP4 GPU `models` test, the 70B
  evidence is the logit dumps above): 9/9 passed.
- Workstation `native` build (hostlock, before the second rebase): compiles, rc 0 (the new kernels
  are sm_121-only).
- `nv4p-qual2`: above.
- Final runs on the final tree (before the rebase onto `13203745`, which touched only approvals,
  the Scout README, plan/model-support/CHANGELOG text and one frozen test-id file): `nv4p-shared5`
  (spark, `--shared --mem 48G`, `-LE 'models|timing'`): **5,131 of 5,131 passed**; the one Skipped,
  `MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`, is read with -V as "the media module
  decodes these" (the build has the module), and three Disabled timing tests did not run.
  `nv4p-final-a` step 2 (spark, `--gpu`, `models-large`, `Qwen38|[Nn]vfp4|NVFP4`): 10/10 passed,
  none skipped. `nv4p-m9` (spark-b, `--gpu-functional`, the Llama/NVFP4 `models` selection):
  9/9 passed, none skipped. `nv4p-m7` (spark, `--gpu-functional --mem 60G`,
  `-L models -LE models-large -R 'Qwen38|[Nn]vfp4|NVFP4'`): 20/20 passed, none skipped.
