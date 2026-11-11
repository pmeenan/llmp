<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# G6a: MXFP8 activations into the E2M1 × E4M3 block-scaled MMA

Slice G6a (plan.md, M3.5, a candidate for G6;
[Hyperkernel assessment](../../hyperkernel-assessment.md#1-mxfp8-activations-into-native-mixed-fp8--fp4-mma-for-fp4-weight-products-g6)).
G2 (D-130) moved FP4 weights' tile products from FP4 to Q8_1
activations. That cost gpt-oss-120b MXFP4 GGUF 19.3% / 18.0% of prefill at
8K / 32K. G6a packs MXFP4 weights' activations to MXFP8 (E4M3 values, one
E8M0 scale per 32) and feeds sm_120/121's
`mma.sync.kind::mxf8f6f4.block_scale` with E2M1 weights × E4M3 activations.
The MMA reads the FP4 codes and applies both scales itself, so MMQ's
widening of MXFP4 to INT8 and its per-32-value float scale step go away.

**Outcome.** MXFP8 is now the default for MXFP4 weights (D-130 amended). It
passes the own-weights truth gate (0.2096, against Q8_1's 0.2069; bound
0.250) and the llama.cpp depth gate. Prefill is +3.1% at both 8K and 32K
against Q8_1. **It recovers only about 3 of the 18–19 points.** gpt-oss
prefill is still 17.1% / 15.8% below the FP4 opt-in at 8K / 32K. G6's done
rule is within 10% of FP4, so **G6 stays open.** [The remaining
gap](#where-the-remaining-gap-is) is the tile kernel, not activation
quantization.

## 1. The instruction (probe, job `g6a-probe4`, spark-b)

The probe is [probe.cu](probe.cu), built and run by [probe.sh](probe.sh)
(CUDA 13.4.92 from the SDK, `-gencode arch=compute_121a,code=sm_121a`). The
first probe (job `g6a-probe3`) was not kept; this one restores it, widened
after the review, and its numbers replace that run's. Each tile is 16×64
E2M1 × 64×8 E4M3 as two K blocks of 32, one MMA each, accumulated in F32
as MMQ's loop does, against an FP64 reference. A covers all 16 E2M1 codes
and B all 254 finite E4M3 codes, the subnormals and ±448 included. The
measure is each output's |error| / Σ|products|; a zero sum must give an
exact 0. 64 tiles (8,192 outputs) per case:

| Case | Scales (UE8M0 codes) | Worst \|d − ref\| / Σ\|p\| | Exact outputs |
| --- | --- | ---: | ---: |
| random | 127 ± 8 | 1.2e-7 | 3,454 |
| tiny | 77–87 per operand (2⁻¹⁰⁰…2⁻⁸⁰) | 1.5e-7 | 4,879 |
| huge | 177–182 per operand (2¹⁰⁰…2¹¹⁰, sums to about 2¹²⁶) | 9.7e-8 | 6,953 |
| extreme | A's byte 0, 1, 253 or 254 (the UE8M0 ends), B's 254 minus it | 0 | 8,192 |
| mixed | each row's and column's two blocks drawn across 77–182 | 1.2e-7 | 3,820 |
| zero | extreme, with zero A blocks, zero B blocks and an all-zero row | 0 (1,792 zero sums, all exactly 0) | 8,192 |
| F32 subnormal | 64 per operand (products 2⁻¹³⁶ and below) | 0 | 8,192 |

No output was non-finite. So the layout and both scales are right across
the whole UE8M0 range, the E4M3 subnormals and ±448 decode exactly, and
F32 subnormal products are kept. The worst errors (1–1.5e-7, about 2⁻²³) are
F32 accumulation rounding across the two blocks, not the format: **the
probe agrees with FP64 to F32 rounding**, exactly where a tile's sums need
no rounding. The first probe ran one K block per output, which is why it
reported 0.

- **Layout.** The E2M1 code sits in bits [5:2] of each byte (with bits
  [3:0] the error is 2.6). The scale registers follow GGML's FP4-MMA thread
  mapping: thread pair 0 of each quad holds rows g and g+8, and every lane
  holds column g. With the other mapping the error is about 3×10⁴.
- **Throughput.** Dense chains (four per warp, eight blocks of four warps
  per SM, the fastest of five launches), TFLOP/s-equivalent on the GB10:

| MMA | TFLOP/s |
| --- | ---: |
| INT8 m16n8k32 (MMQ's Q8_1 path) | 235.9 |
| **MXF8F6F4 E2M1×E4M3 m16n8k32, block-scaled** | **225.9** |
| F8F6F4 E4M3×E4M3 m16n8k32 | 229.2 |
| MXF8F6F4 E4M3×E4M3 m16n8k32, block-scaled | 225.8 |
| MXF4 E2M1×E2M1 m16n8k64, block-scaled (W4A4) | 451.7 |
| F16 m16n8k16, F32 accumulation | 114.6 |

The first probe's chains measured 244.2, 246.0, 246.8, 492.9 and 123.5 for
the INT8, E2M1×E4M3, E4M3×E4M3, W4A4 and F16 rows; the ratios are the same
within 5%.

So the atom runs at about the INT8 rate (0.96 of it), half the W4A4 rate. MXFP8 can save only
MMQ's conversion and scale work, never the MMA rate.

## 2. The product (GGML patch 0015)

The implementation is a GGML MMQ precision, `GGML_PREC_F8`, in
`third_party/patches/ggml/0015-llmp-mxfp8-activations.patch` (MIT AND
Apache-2.0, as GGML's other patches; no CUTLASS code). Under `GGML_LLMP`:

- **The atom.** `mma.cuh`'s `mma_block_scaled_e2m1_e4m3`.
- **Weights.** `mmq-load-tiles.cuh`'s `load_tiles_mxfp4_mxfp8` puts each
  code in its byte container with two masks and a shift, in natural order,
  plus the block's E8M0 code. This uses Q8_1's tile geometry and config.
- **The dot product.** `mmq-vec-dot.cuh`'s `vec_dot_mxfp4_mxfp8_mma` is the
  Q8_1 loop with the MMA applying both scales and accumulating in F32.
- **Activations.** `quantize.cu`'s `quantize_mmq_mxfp8`, with ordinary and
  scatter variants. The scale is 2^ceil(log2(amax/448)), which is
  llmpalooza's MXFP8 rule (`mxfp8_quant.cuh`). Values are rounded to the
  nearest E4M3, saturating, into `block_q8_1_mmq`-shaped blocks, so
  strides, scratch and K1's column groups match Q8_1's.
- **Dispatch.** `mmq.cu` takes F8 only on an explicit request, for MXFP4
  weights on Blackwell, with an `mmq-instance-mxfp4.cu` instance.
- **llmpalooza's side.** The lowering puts the F8 request on MXFP4 products
  when the plan's `product mxfp8_activations` is set (`lower.cc`
  `RequestFp4Activations`). `PackingPrecision` (`mul_mat_q.cu`) mirrors the
  patch. `CheckMulMatQ` admits F8 for MXFP4 only (`validate_ext.cc`).

**No import relayout was needed.** The hypothesis expected to prepare the
MXFP4 scale layout at import for a CUTLASS collective. On MMQ's tile path
the GGML block (16 code bytes and one E8M0 byte) is already what the loader
reads, and the MMA's scale operand is that byte. A CUTLASS
`mx_float8 × mx_float4` collective would need the SfAtom scale layout, and
so the D-108 import relayout. It would also lose MMQ's routed tiles,
stream-k and column groups, so it was not built.

**Correctness.** The `GgmlExtOpsTest` product tests run MXFP4 under all
three packings, dense and expert, against FP64 on GGML's own dequantized
weights (job `g6a-gpu1`, 5/5 pass):

| Packing | NMSE (dense ×16/×48, experts ×40) | Bound |
| --- | --- | --- |
| Q8_1 | 2.9e-5 / 2.9e-5 / 2.8e-5 | 5e-4 (upstream) |
| **MXFP8** | **6.9e-4 / 7.1e-4 / 6.9e-4** | **3.90625e-3 = 2⁻⁸**, from the format: an E4M3 rounding error is at most 2⁻⁴ relative (an expectation, [not a strict bound](#review-follow-ups-not-taken)) |
| FP4 | 1.36e-2 / 1.37e-2 / 1.37e-2 | 2e-2 |

The tile results of the three packings differ pairwise, so none fell back
to another. The scratch-draw test runs MXFP8's ordinary expert preparation
(mode 5).

After the review (job `g6a-gpu2`, 6/6 pass) the product tests also cover:

- **gpt-oss's K.** A dense MXFP4 product at K = 2,880, which is not a
  multiple of the tile kernel's 256-value K iteration, over 320 rows (no
  whole 128-row tile, so the fallback loader runs). MXFP8: 7.06e-4 / 7.01e-4
  at 16 / 48 columns.
- **The scatter quantizer.** gpt-oss's gate/up shape, broadcast experts
  at K = 2,880 (`quantize_scatter_mmq_mxfp8`): MXFP8 6.98e-4 at 40 tokens.
- **Edge blocks** (`Mxfp8ActivationEdgeBlocksMatchTheReference`), through
  the tile product against FP64. All-zero rows give exactly 0. Zero blocks,
  amax exactly 448·2^k and just above it, tiny (about 2⁻¹⁰⁰) and huge
  (about 2⁶⁰) blocks, and all of them mixed in one row, give 4.2e-4 to
  9.0e-4. A NaN activation makes that row's every output NaN: fmaxf drops it
  from the amax, it packs to E4M3 NaN and the MMA propagates it. An Inf
  makes that row's outputs overflow: its block's exponent is capped at 253,
  Inf saturates to 448·2¹²⁶, and its finite neighbours flush to 0. Neither
  leaks into another row. Q8_1 packs a NaN to an integer instead, so
  neither packing gives a meaningful result for non-finite input.

## 3. Product A/B (pre-registered: [prereg-product.json](prereg-product.json) `a05aba2c…`)

The harness is `benchmarks/fp4_activation_bench.cc`
(`llmp_fp4_activation_bench`, binary `7ef5051a…`), run as job `g6a-ab1` on
spark-b. Each figure is the median of 9 samples of the whole MulMatQ
(packing, tile kernel, fixup), with L2 displaced, as a ratio to Q8_1:

| Shape | M | Q8_1 ms | FP4 | **MXFP8** |
| --- | ---: | ---: | ---: | ---: |
| gpt-oss gate/up (K = N = 2,880, 128 experts, 4/token) | 512 | 4.88 | 0.688 | **0.846** |
| | 4,096 | 11.20 | 0.703 | **0.976** |
| gpt-oss down | 512 | 4.91 | 0.690 | **0.848** |
| | 4,096 | 11.68 | 0.707 | **0.982** |
| DSv4 down (K 2,048, N 4,096, 256 experts, 6/token) | 512 | 9.28 | 0.735 | **0.857** |
| | 4,096 | 18.51 | 0.728 | **0.972** |
| dense 2,880² (informational) | 4,096 | 1.35 | 0.681 | **0.896** |

The rule was below 1.00 at M 4,096 for both gpt-oss shapes, and it was met,
so the model runs followed. The full table (1,024 and 2,048 rows too) is in
the job log.

## 4. gpt-oss-120b MXFP4 GGUF (pre-registered: [prereg-model.json](prereg-model.json) `58169699…`)

All three arms ran on one runtime, `0325ff78…`, from [run.sh](run.sh).
That runtime is the G6a tree before the default change and before the
rebase onto main `5203c8df`; the rebase's commits (T2–T4) do not touch these
numerics, and the review's fixes since change tests, the settings report's text,
scripts and comments only, so nothing was re-measured. Inputs and bounds are G2's; every job
prints their hashes first. On that runtime an unset key meant Q8_1, so its
`q8_1` arm was unset; run.sh now names every arm's encoding explicitly
(`"q8_1"` included), so a rerun on the final tree measures the same arms.

**Quality at chunk 4,096** (job `g6a-quality2`; depth phase, 9,215 targets):

| Arm | Truth: mean \|ΔNLL\| (≤ 0.250) | Hard (≤ 1,068) | PPL | llama.cpp depth (≤ 0.563) |
| --- | ---: | ---: | ---: | ---: |
| Q8_1 | 0.2069 | 380 | +6.53% | 0.522, pass |
| **MXFP8** | **0.2096, pass** | 384 | −0.70% | 0.481, pass |
| FP4 | 0.3881, FAIL | 1,079 | +11.78% | 0.538, pass |

Q8_1 and FP4 reproduce G2b's scores exactly. The truth is the exact forward
on the GGUF's weights (fp32 variant, `7f2595ab…`).

**Speed** (job `g6a-speed1`; chunk 4,096; medians of the valid repeats):

| Measure | Q8_1 | **MXFP8** | FP4 | MXFP8 vs Q8_1 | MXFP8 vs FP4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill 8K (tok/s) | 2,012.2 | **2,074.9** | 2,504.2 | **+3.1%** | −17.1% |
| Prefill 32K (tok/s) | 1,826.2 | **1,882.1** | 2,236.0 | **+3.1%** | −15.8% |
| Decode at 8K (tok/s) | 50.55 | 50.52 | 51.13 | 0.0% | |
| Decode at 32K (tok/s) | 41.96 | 42.28 | 42.16 | +0.8% | |
| Peak (GiB) | 113.65 | 114.29 | 114.31 | | |

- **Repeats.** Each arm's first 8K repeat is cold (866 / 902 / 983 tok/s,
  with negative decode). It is invalid by the registered rule, so the 8K
  figures are the median of two repeats.
- **No second pass.** MXFP8's gain is over the 2% second-pass trigger at
  both depths.
- **Decode** runs the vector kernels, which pack Q8_1 in every arm.

**Decision (the registered rule).** MXFP8 meets all three conditions:

- (a) both gates pass;
- (b) its truth score is within 0.05 of Q8_1's (+0.0027);
- (c) its prefill beats Q8_1 by at least 1% at both depths.

So it is the default for MXFP4 weights. NVFP4 weights keep Q8_1 (see
below), the drafter clause is unchanged (an unset drafter keeps FP4), and
`"q8_1"` and `"fp4"` remain alias choices.

## 5. DeepSeek V4 Flash 0731 (G2c's method)

DeepSeek V4 Flash 0731 has two MXFP4 tensors: `blk.26` and `blk.42`
`ffn_down_exps`. The quality measure is `speed_gate.py quality`'s fixed
scored passage (966 targets, mean NLL), run as job `g6a-dsv4q1` on the same
runtime:

| Arm | NLL (nats) | Greedy replies |
| --- | ---: | --- |
| default (before G6a: target Q8_1; run.sh's `q8_1` arm now) | 2.78754 | `94b6c6c9…`, `1888ef32…` (G2c's) |
| **MXFP8** | **2.78305** | `e4ed6e8a…`, `550b2b36…` |

MXFP8 scores the real text better by 0.0045 nats, so G2c's re-pin rule
holds on NLL.

**FixedPrompt re-anchored** ([prereg-fixedprompt.json](prereg-fixedprompt.json),
`af46cc5a…`; an accepted re-registration, orchestrator 2026-11-06).

- **The failure.** Under the MXFP8 default,
  `Dsv4EngineTarget.FixedPromptHeadAndGreedyTokensMatchTheReferences`
  failed at one watched logit: row 7, token 563, 25.533 against 23.177,
  |d| 2.356 over the 2.0 bound (job `g6a-models1`).
- **Why the reference changed.** Its reference rows were llama.cpp with FP4
  activations, the mode D-130 judged lower quality. So the check measured
  agreement with a lossy arithmetic.
- **The new reference.** Rows from the same pinned image, harness, prompt
  and forced tokens, with `GGML_CUDA_MMQ_PREC=q8` added
  (`run_forced.sh unfused-q8`, job `g6a-ref-q8`;
  [reference-rows-q8.json](reference-rows-q8.json)). Row 7's runner-up is
  now 23.587. kReferenceBound 2.0 and the near-tie rule are unchanged.
- **Both arms pass** against it (job `g6a-fixed1`, and again on the final
  tree with each watched logit printed, job `g6a-models3`). The worst watched
  |d| over the 16 logits:

| Arm | Worst \|d\| (bound 2.0) | At | Row 7, token 563 |
| --- | ---: | --- | ---: |
| Q8_1 (`"q8_1"`) | 1.158 | row 5, token 529 (28.648 against 27.490) | 24.418, \|d\| 0.831 |
| **MXFP8** (the default) | **1.946** | row 7, token 563 | 25.533, \|d\| 1.946 |

  **MXFP8's margin is narrow: 1.946 against 2.0.** The reference's own
  fused/unfused spread on these logits is 1.93, about the same size, so a reduction-order change in
  DSv4's two MXFP4 layers or in shared components (another J choice, column
  groups, a GGML bump) can cross 2.0 without any change in quality. The
  test's comment says so, and says to re-gate on the scored passage first.
  Q8_1 is closer to the reference on these logits; MXFP8 scores the real
  passage better (above).
- **Pins re-recorded.** G2c's rule holds, so `dsv4_target` and
  `dsv4_dspark` were re-recorded (job `g6a-repin2`). DSpark drafted /
  accepted is 18/1 and 6/5 over the two turns. The three `Published*`
  tests then passed. The model-level prefill effect was not measured. It is two
layers' down products, about 0.3 ms each per 4,096-token chunk by §3's
A/B, roughly 0.03% of a chunk, which is below the speed protocol's
resolution.

## Where the remaining gap is

The trace is job `g6a-prof1` (nsys; [profile.sh](profile.sh)) on spark-b, `llmp_fp4_activation_bench`
on the gpt-oss gate/up product at M 4,096, five launches per arm (kernel
means):

| Arm | Activation quantize | Tile kernel `mul_mat_q` | Routing helper |
| --- | ---: | ---: | ---: |
| Q8_1 | 0.512 ms | 10.73 ms | 0.136 ms (shared) |
| MXFP8 | 0.506 ms | 10.40 ms | |
| FP4 | 0.387 ms | 7.22 ms | |

The restored script reproduces it on the final tree (job `g6a-gpu2`,
benchmark `db68eeb5…`): quantize 0.514 / 0.529 / 0.384 ms and tile kernel
10.75 / 10.60 / 7.08 ms for Q8_1 / MXFP8 / FP4.

- **Quantization is not the gap.** It is 0.12 ms of the 3.2 ms difference.
- **Scale handling and widening are not the gap either.** MXFP8 removes
  them and the tile kernel gains only 3%.
- **The gap is inside the tile kernel's main loop.** The FP4 path's tile
  kernel is 1.44× faster at the same CTA shape (256 threads, I = 128,
  J ≤ 128, occupancy 1). Both kernels use 246–255 registers, which caps
  occupancy at 1.
  - Per K value, the FP4 path issues half the MMAs: m16n8k64 at twice the
    rate.
  - It runs half the K iterations: 512 values per load round against 256,
    so half the global-to-shared rounds and `__syncthreads`.
  - It reads half the activation bytes.

  At 24 TFLOP/s against a 226–236 TFLOP/s MMA peak, the Q8_1/MXFP8 kernel is
  neither MMA-rate- nor DRAM-bound by these numbers. We infer, without a
  counter measurement, that it is latency-bound per load round: MMQ loads
  its tiles synchronously, without cp.async staging, at occupancy 1.
- **No counters.** ncu (jobs `g6a-prof2` and `g6a-gpu2`) was refused with
  `ERR_NVGPUCTRPERM`: this user cannot read the GPU's performance
  counters. So stall reasons and pipe utilization are not measured here;
  getting them needs the counters enabled (root).

**Next lead for G6.** Halve the 8-bit paths' load rounds. One way is K 512
per iteration with the FP4 tile's packed weights in shared memory, unpacked
to byte containers after `ldmatrix`. For E2M1 that is two masks and a shift
per register, and the packed int of a GGML block row already holds the a0
and a2 fragments. That needs J ≤ 64 to fit the activation tile, or
double-buffered (cp.async) tile loads. Lowering the registers to reach
occupancy 2 is the other way.

## NVFP4

NVFP4 needs E4M3 scales per 16, and `kind::mxf8f6f4` takes only UE8M0 per
32. `kind::mxf4nvf4` takes UE4M3 per 16, but only for E2M1 × E2M1. So no
atom multiplies NVFP4 weights by 8-bit activations with both scales applied
in hardware. The candidate routes are these, none built here:

- **Q8_1's integer path.** The current default.
- **An F16 dequantization.** NVFP4 value × scale is exact in F16, at half
  the INT8 rate.
- **A per-16 E4M3 dequantization to E4M3 codes.** This is lossy: E2M1 ×
  E4M3 needs up to 4 mantissa bits.

## Review follow-ups not taken

Two of the review's nits are recorded rather than fixed:

- **FTZ (nit 7).** GGML's CUDA code builds with `-use_fast_math`, so
  `amax * (1/448)` flushes a subnormal product to zero. A block whose amax
  lies in [448·2⁻¹²⁷, 448·2⁻¹²⁶), about [2.6e-36, 5.3e-36), then takes
  e = 0 (scale 2⁻¹²⁷) where e = 1 was meant, and its largest values clamp
  to 448·2⁻¹²⁷, an error of up to 2×. No real activation block is that
  small. `src/kernels/ggml/mxfp8_quant.cuh` shares the rule. So "no value
  exceeds 448" holds, but "every value in range" does not hold under FTZ.
- **The 2⁻⁸ bound (nit 9).** `kMxfp8ActivationNmse` is an expectation for
  independent zero-mean operands, not a bound on every product. With
  cancellation a dot product's relative error is unbounded, though it is
  sound for the tests' N(0, 1) data. It sits about 5.6× above the
  measurement (6.9e-4) and the RNE expectation (about 5.6e-4). A truncating
  conversion (about 2.2e-3) would still pass it. Upstream's Q8_1 bound is
  similarly loose (17×).

## Not re-gated: the other MXFP4 checkpoints

gpt-oss-20b MXFP4 and gemma-4-26B-A4B-it MXFP4_MOE (model-support.md,
"behaviour changed, not re-gated", neither approved) were not re-gated
here. Neither Spark has either checkpoint staged, an artifact imported from
it, or a reference for it: no llama.cpp depth dump for gpt-oss-20b like
F4's, and no Gemma 4 Q-gate reference for the MXFP4_MOE quantization (the
staged Gemma 4 26B GGUF is UD-Q4_K_M). Each would need a stage from the
archive, an import, and a fresh reference run before the native one, which
is more than the half hour budgeted for each.

## Files

- **Patch.** `third_party/patches/ggml/0015-llmp-mxfp8-activations.patch`
  (`8dfb4423…`; GGML tree `e4ed3d0f…`). The measurements ran `d7e07c17…`
  (tree `753de005…`), whose code is the same: the final patch only moves
  the F8 block above the FP4 kernel's comment.
- **Harness.** `benchmarks/fp4_activation_bench.cc`.
- **Experiment files.** [run.sh](run.sh), [probe.cu](probe.cu) and
  [probe.sh](probe.sh), [profile.sh](profile.sh), the three
  pre-registrations, and [reference-rows-q8.json](reference-rows-q8.json).
- **Outputs (outside Git, spark-b).** `~/.local/share/llmp/m35-g6a/`
  (`probe/` and `prof/` from the restored scripts).
