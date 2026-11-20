<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# XM8c: NVFP4 products over int8 activations (operator stage, 2026-11-19)

Plan item XM8, the NVFP4 target that the [XM8 census](../m35-xm8/README.md) found. Bounds and
decision tree: [prereg.json](prereg.json), written before any run. **Status: closed (2026-11-19): kernels built and unit-tested; nothing selects them for a served
checkpoint, so default serving is unchanged. The int8 opt-in key value is withdrawn (not offered); the
FP4 decode input stays behind `product declared_fp4_decode` (off). See Outcome.**

## Kernel ([nvfp4_w4a8.cu](../../../src/kernels/decode/nvfp4_w4a8.cu))

- **Quantization (kInt8).** One thread per 16-value block of an input row: int8 =
  rint(x · 127 / max|x|), an F32 scale max|x| / 127, a factor of 1/2 per row (the weight
  integers are 2 · value). It is lossy in the activations only. The time is included in every
  W4A8 cell below.
- **Product.** A warp computes four output rows and walks K in 64-value columns (an atom
  column). It expands E2M1 codes to int8 2 · value with three `__byte_perm` (a magnitude
  table, its negation, and a sign select), then does four `__dp4a` per 16-value block and per
  input row, `acc += (float)isum · (w_scale · x_scale)`.
  - Split: four adjacent rows.
  - Scale atoms: rows r + 32 · o of one atom. The block first stages its 128-byte line of every
    atom into shared memory (opting into more than 48 KiB for K 28,672). Without staging, atoms
    lost 4-8% at 1-2 rows with cold scales (the F7f lesson; table in screen-summary.txt).
- **Forms.** Rows 1, 2, 4 and 8 a launch; 16 rows take two launches. A GLU form reads both
  weights over one quantized input. Each row's arithmetic is fixed (column, block and dp4a
  order), so the products are row-invariant.
- **FP4 input (kFp4, built 2026-11-19).** The declared-W4A4 input: the GEMM's
  `QuantizeDenseRows` arithmetic, ported (MIT AND Apache-2.0) into
  [nvfp4_quantize.cuh](../../../src/kernels/device/nvfp4_quantize.cuh) and built with GGML's
  `-use_fast_math` ([nvfp4_w4a8_fp4.cu](../../../src/kernels/decode/nvfp4_w4a8_fp4.cu)), held
  as int8 2 · code, the block's E4M3 value as F32 and a row factor of row scale / 4; the
  epilogue multiplies by one F32 product (factor × tensor scale), as the GEMM's alpha. Each
  block's term is exact in F32 in both kernels, so the products are exact to the declared
  quantization and differ from the GEMM's only in the order the block terms are summed.
  Checked on spark-b (GB10): qwen38_fast_test `DeclaredFp4DecodeInputIsTheGemmsQuantization`
  (identity weights: every dequantized activation bit-equal to the GEMM's output; random
  weights: both products within F32 summation order of the FP64 sum over the same quantized
  values; rows 1/3/8 and atoms vs split bit-equal) and decode_gpu_test
  `Nvfp4IntegerProductsAreBoundedAndRowInvariant` (int8 ≤ 0.02 rel RMS, row invariance of
  product and GLU for both inputs). Not yet selectable.

## Operator screen (spark-b, `llmp_decode_templates --case nvfp4_w4a8`, 8 cold weight copies)

Ratio = production time / W4A8 time; disjoint batch ranges unless marked. Production means
the vector kernel to `Nvfp4VectorRows` and the tiles past it (split), or F7f's atoms vector
forms at every row count. Atoms rows of 4 and above run only in D-092 verify plans; elsewhere
the declared GEMM takes rows from 4 (N >= 5120) or 5. Relative RMS against the F32 outputs:
at most 0.0060 in every cell (prereg bound 0.02). Full per-cell table:
[screen-summary.txt](screen-summary.txt).

| Product | r1 | r2 | r3 | r4 | r5-r8 | r12-r16 |
| --- | --- | --- | --- | --- | --- | --- |
| Split, Llama 70B gate/up GLU K8192 N28672 | 1.07 | 1.05 | 1.34 | 1.78 | 2.38-3.20 | (tiles: 1.06-1.07 as product) |
| Split, Llama 70B down K28672 N8192 | 1.11 | 1.31 | 1.36 | 1.67 | 1.82-2.49 | 0.92-1.00 (tiles win) |
| Split, Llama 70B q/o K8192 N8192 | 1.02 (overlap) | 1.03 | 1.49 | 1.22 | 2.33-3.11 | 1.27-1.28 |
| Split, Llama 70B k/v K8192 N1024 | 0.93 (overlap) | 1.29 | 1.84 | 2.28 | 2.10-2.80 | 2.93-3.53 |
| Atoms staged, Llama 70B GLU K8192 N28672 | 0.99 (slower) | 1.00 | 1.03 | 1.03 | 2.41-3.61 | 3.05-3.91 |
| Atoms staged, Llama 70B down K28672 N8192 | 1.01 | 1.08 | 1.49 | 1.85 | 2.25-2.56 | 1.53-1.60 |
| Atoms staged, Llama 70B q/o K8192 N8192 | 0.98 | 1.00 (slower) | 1.03 | 1.04 | 1.26-1.31 | 1.21-1.22 |
| Atoms staged, Llama 70B k/v K8192 N1024 | 0.96 (slower) | 0.99 | 1.04 | 0.98 | 1.39-1.51 | 1.51-1.64 |
| Atoms staged, Qwen3.8 27B GLU K5120 N17408 | 0.98 (slower) | 1.00 | 1.05 | 1.04 | 2.32-3.35 | 2.86-3.60 |
| Atoms staged, Qwen3.8 27B down K17408 N5120 | 1.06 | 1.17 | 1.09 | 1.14 | 1.26-1.30 | 1.16-1.18 |

Scout's shapes (screened before staging) follow the same pattern: the GLU is 2.1-4.3x at 5-16
rows. Unstaged atoms lost 4-21% at one row.

## Findings

1. **The census gap is real and dp4a closes it (prereg branch: wins exist).** From 2 rows on
   split, and from 5 rows on atoms, the W4A8 product runs at about the one-row time. For
   example, Llama GLU split at 7 rows takes 1,182 us against production's 3,778 us, and
   one-row production takes 1,236 us. The F32 kernel's per-row cost (activation loads and FMAs)
   is gone.
2. **Where the served NVFP4 checkpoints are, the default plans gain little.** Llama 3.3 70B,
   Scout and Qwen3.8 27B (MLPs; its attention is FP8) all declare W4A4 and use atoms.
   - Outside verify plans, the declared GEMM takes their products from 4 rows (N >= 5120).
     That leaves rows 1-3, where staged W4A8 is at parity at 1-2 rows (0.96-1.06) and 1.03-1.49x
     at 3 rows.
   - The large wins are in D-092 verify plans: Qwen3.8 27B with its MTP drafter verifies 2+
     rows, and atoms at 5-16 rows gain 1.2-4x.
   - A verify plan must keep each row's arithmetic equal to the one-row step's. So a mode used
     there runs at every row, including the one-row step, where it is at parity.
3. **Split NVFP4 (weight-only checkpoints) gains 1.3-3.1x from 2 rows.** None of the three
   models here takes the split vector path for its served linears, so no end-to-end cell
   exercises it yet.

## FP4-input screen (2026-11-19, [screen-fp4.txt](screen-fp4.txt))

Rows 1-4, all three models, after the quantizer took one thread a block across the row (it
was one 128-thread block a row: 70 us at K 17,408). Ratio = production / FP4-input W4A8.

- **Scale atoms (every served NVFP4 checkpoint): no class wins at 1-3 rows.** 1 row
  0.66-0.97 (slower nearly everywhere: Scout N 1024 0.66-0.67, others 0.89-0.97); 2 rows
  0.74-1.04 (Llama down GLU 1.24 the exception); 3 rows 0.84-1.37 with products of every
  output class losing on some shape (Llama q/o 0.96, Qwen 27B down 0.92, k/v 0.84). So the
  declared FP4 input is **not selected outside verify plans**, and its verify-plan use waits
  on the end-to-end speculative cell (1-row parity does not hold at the operator).
- The cost is the quantization: FP4 runs 5-27 us behind int8 on the same product (int8 itself
  is at 0.95-1.04 at one row). The row amax then read the row with a scalar load an iteration;
  it now issues float4 loads, four in flight (re-measured below: no change).
- Split (no served checkpoint takes it): FP4 wins at 3 rows on every shape (1.22-1.68); int8
  wins at 3 rows on every shape (1.31-1.98), at 2 rows on most, at 4 on GLUs.

## Selection (plumbed 2026-11-19, AcceptsW4A8 in implementations.cc)

- Declarations `llmp.decode.vector[_glu].nvfp4.{split,scale_atoms}.{w4a8,w4a4}` (Bound::w4a8),
  priority above the F32 vector forms, transient scratch `Nvfp4W4A8Scratch` (256-byte aligned)
  through selected_products.cc.
- int8 (was a per-alias key `nvfp4_activation_encoding = "int8"`, withdrawn before landing; ProductPolicy
  `nvfp4_int8_activations`, option `nvfp4_int8_inputs`; default "f32"; mappings and image
  serving rules may not enable it; reachable only for experiments through `LLMP_DIAGNOSTIC_TARGET_POLICY`): split weights from 3 rows to `Nvfp4VectorRows`; every row of
  a D-092 verify plan, both layouts.
- FP4 (declared W4A4): verify plans only, and only under the policy choice
  `product declared_fp4_decode` (off by default) until its end-to-end cell wins.

## Outcome (2026-11-19)

All numbers: spark (Qwen3.8 27B) and spark-b (Llama 3.3 70B), GB10, `spark-job --gpu`, page cache
dropped before every server start, arms alternated, main = refbuild 8d608b8c (b66a0f18).
Scripts: [e2e.sh](e2e.sh), [quality.sh](quality.sh), [verdict.py](verdict.py).

1. **FP4-input screen, re-run after the float4 amax** (job xm8c-fp4b,
   [screen-fp4.txt](screen-fp4.txt)): unchanged within 0.07 either way. Scale atoms at one row: 0 of 26
   shapes win (0.62-0.98); 2 rows 1 of 26; 3 rows 8 of 26 (0.84-1.34); split wins at 3 rows on every
   shape (1.24-1.87). Max relative RMS 0.098 (bound 0.3, FP4 inputs). The float4 loads did not move the
   quantization cost, so FP4 stays out of every plan that runs the one-row step.
2. **Quality, int8 mode: the prereg's cells are vacuous on this checkpoint.** Qwen3.8 27B NVFP4 is
   declared W4A4 (scale atoms, FP8 attention). Outside row-invariant verify plans the int8 form
   selects split weights only, and `exact_verify` is qualified only on Gemma GGUF (here
   `exact_verify=false (fallback)`), so no 27B plan selects it. Measured: depth at chunk 8, int8 on
   (job xm8c-qint8) against off (main's runtime, job xm8c-qoff8): the 9,216-ID dumps' distances to
   F17's BF16 truth are **identical** (mean |dNLL| 0.19602, hard 379, |PPL delta| 3.1015 % for both;
   reference worst self-pair 0.2021 / 398 / 0.171 %), the mode did not act. Chunk 1 was not run (the
   same selection rule excludes one-row atoms; jobs xm8c-qoff1/qint1 were killed). No served
   checkpoint reaches the mode, and no F17 dump route exercises a verify plan, so the mode cannot
   be qualified: per the prereg's decision tree **the per-alias key is withdrawn before landing**
   (no setting selects the int8 products; the kernels and the `nvfp4_int8_activations` and
   `declared_fp4_decode` policy choices stay, mappings and image rules refuse them, and experiments
   reach them through `LLMP_DIAGNOSTIC_TARGET_POLICY`). Re-offering it needs a served split-layout NVFP4
   checkpoint (weight-only ModelOpt) and a truth gate on it.
3. **End to end, Qwen3.8 27B NVFP4 speculative C1 with MTP** (drafter 87f58820, depth 1,024, gen 128,
   3 repeats x 3 runs per arm, job xm8c-spec2), decode tok/s:

   | Arm | Range (9 repeats) | vs main |
   | --- | --- | --- |
   | main | 21.43-21.98 | 1.000 |
   | this tree, int8 key on | 21.28-22.12 | overlaps |
   | this tree, `declared_fp4_decode` on | 21.37-21.88 | overlaps |
   | this tree, default | 21.33-21.88 | overlaps |

   Neither arm wins (nothing near 1.05x), and none engages a new kernel: the 27B's verify plans are
   not row-invariant, so both selections are verify-plan-only and absent. `declared_fp4_decode`
   therefore **stays off** (its operator screen loses on atoms at 1-3 rows anyway); no default flip.
   The int8 arm ran before the key value was withdrawn.
4. **Default parity** (B27 and B70 below): the tree at its defaults against main.

**Default parity (decode tok/s, `bench.py batch`, 1,024-token prompts, 128 generated; 3 runs an arm,
alternated, spark-job `--gpu`):** this tree's defaults against main, both key and policy at their
defaults, so no cell is meant to move.

| Cell | Qwen3.8 27B NVFP4 (spark, job xm8c-b27) main | tree | Llama 3.3 70B NVFP4 (spark-b, job xm8c-b70c) main | tree |
| --- | --- | --- | --- | --- |
| C1 | 12.35-12.49 | 12.44-12.51 | 5.13-5.50 | 5.42-5.50 |
| C2 | 23.35-23.72 | 23.65-23.67 | 10.58-11.04 | 10.57-10.61 |
| C4 | 39.77-40.69 | 40.61-40.68 | 18.56-18.81 | 18.60-18.72 |
| C8 | 54.21-54.81 | 54.08-54.29 | 34.92-35.09 | 34.97-35.23 |

Every tree range lies inside main's, or overlaps it by run noise (C8 27B 54.08-54.29 against
54.21-54.81: 0.998). The 70B prompts are the Qwen corpus IDs mapped into the Llama vocabulary
(`id % 120000 + 256`: a dense model's decode speed does not read the text); main's first 70B run
(5.13 / 11.04 / 18.81 / 35.09) was its cold first start.


## What a later slice may take from this

- The split-layout kernels (weight-only NVFP4: 1.3-3.1x from 2 rows on the operator screen) are ready
  and unit-tested; they need a served split NVFP4 checkpoint and a quality gate against its truth.
- The declared-W4A4 FP4 input is bit-exact to the GEMM's quantization (qwen38_fast_test), but its
  quantization costs 5-27 us a product: it only wins on split weights (3+ rows) and on atoms from
  3-4 rows, where the declared GEMM already takes the rows (N >= 5120).

## Next as handed over before the FP4 screen (kept for the record)


1. **FP4 input: done** (above); its operator screen (`--case nvfp4_w4a8`, template
   `nvfp4_w4a8_fp4`, `summary.py` marks those rows "fp4") is the next measurement.
   Was: **FP4 input (declared W4A4, default-eligible).** Port the GEMM's activation quantization
   (`llmp_moe.cu` `QuantizeDenseRows`, `QuantizeBlock`, `BlockAmax`; MIT AND Apache-2.0
   provenance) into a shared header. Then emit int8 2 · code, the UE4M3 scale and a row factor
   of row_scale / 4. A unit test checks the codes and scales against the GEMM's, and the products
   against an FP64 sum over the same quantized values.
2. **Plumbing.**
   - (Withdrawn before landing: the per-alias key `nvfp4_activation_encoding`.) Add a ProductPolicy flag. Map it to a
     selection option, as `declared_fp4_inputs` reaches `execution::kDeclaredFp4Inputs` (policy.cc,
     select.cc).
   - Add a decode Template for the W4A8 product and GLU (implementations.cc), with rows 1-16,
     row-invariant, and a transient workspace of `Nvfp4W4A8Scratch`.
   - Wire the launch through selected_products.cc.
3. **Selection by measured rows.** Use this screen's table per layout and output class:
   - split from 2 rows (k/v at N 1024 from 2);
   - atoms from 3 rows outside verify plans, and in verify plans (FP4 input) at every row only
     where the speculative C1 cell holds main's range.
4. **Quality.** Run the prereg's Qwen3.8 27B depth cells (chunk 1 and 8) against F17's BF16
   truth (on spark).
5. **Speed.** Run the end-to-end gates: 27B NVFP4 C1/C2/C4/C8 and speculative C1 with MTP; 70B
   C1-C8.
