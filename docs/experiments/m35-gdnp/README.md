<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GDNP: chunked Gated DeltaNet prefill (M3.5, 2026-11-19/20)

`attention.gdn`'s prefill recurrence ran token by token
(`llmp.gated_delta_net.lanes`, F32 CUDA cores). vLLM runs FlashInfer's
chunked kernel on BF16 tensor cores. This slice adds a chunked recurrence
to the shared GGML module and selects it for prefill, for every model that
uses `attention.gdn` (Qwen3.5/3.6/3.8, Ornith, Flash Next) and every format.
Part 1 (2026-11-19) built it on BF16 operands; part 2 (2026-11-20) found
where its error came from and replaced it with BF16 pairs (below,
"Precision"), so the landed kernel is within about 16-bit rounding of the
FP64 recurrence. Bounds and decision trees: `prereg.json` (part 1, before
its screen, dumps and gate) and `prereg-2.json` (part 2, before the pairs
kernel's quality dumps, gating screen and speed gate).

## Census (main `5739f804`, Qwen3.8-27B FP8, one warm 8,192-ID prefill)

Native from an nsys census (`census.sh nsys-native`, spark): busy 4,592 ms,
of which the GDN layers' own kernels (48 layers, two 4,096-row chunks):

| Kernel | ms | Calls | What |
| --- | --- | --- | --- |
| `GdnLanesKernel` | 281.4 | 96 | the recurrence, a token at a time |
| `GdnConvKernel<float>` | 140.5 | 96 | conv, SiLU, q/k L2 norm (F32 out, 336 MB a call at ~230 GB/s) |
| `GdnNormGateKernel` | 130.1 | 96 | gated RMS norm (F32 in and out) |
| `k_bin_bcast_unravel<op_repeat>` | 115.1 | 192 | key-grouped q and k repeated to 48 heads (`GroupedKeys`) |
| `Bf16Kernel` + `cutlass_80_wmma ... bf16` | 53.0 + 40.9 | 96 + 192 | the alpha and beta products' BF16 input and GEMMs |

vLLM's nsys census of the same request captured no kernels (a 68 KB trace),
so its recurrence was timed per operator in its image instead
(`vllm_ops.sh`, spark-b; BF16 q, k, v as vLLM passes them):

| Tokens | FlashInfer `chunk_gated_delta_rule` (SM120 CuTe DSL) | FLA Triton (vendored) | native lanes |
| --- | --- | --- | --- |
| 512 | 0.100 ms | 0.576 ms | |
| 4,096 | 0.713 ms | 4.337 ms | 2.93 ms (census) |
| 8,192 | 1.297 ms | 8.469 ms | |

## Change

- **Kernel.** `llmp.gated_delta_net.chunked` (`src/kernels/ggml/gdn_chunked.cu`,
  `GdnChunkedKernel<8>`): the same GGML node in 64-token chunks, in the WY/UT
  form of the chunked delta rule, on `mma.sync` m16n8k16 over BF16 pairs with
  F32 accumulation. One CTA a value head (eight warps, 89,600 B of shared
  memory); the state S^T stays in the warps' accumulators across chunks.
  Per chunk: the strictly lower A = beta e^(gc_i - gc_j) K K^T and the lower
  P = scale e^(gc_i - gc_j) Q K^T (upper tiles skipped), the F32 inverse
  T = (I + A)^-1 by blocked forward substitution, then R^T = V^T -
  gamma o (S^T K^T), D^T = R^T (T diag beta)^T, O^T = scale gamma o (S^T Q^T)
  + D^T P^T and S^T <- e^gc_last S^T + (D^T o e^(gc_last - gc)) K. Unlike
  FLA it never forms W or U. The next chunk is prefetched into L2. Written
  independently (Apache-2.0).
- **Selection.** Capability rank 3 over the lanes kernel's operands from 64
  tokens (`kGatedDeltaNetChunkedTokens`); decode and verify (at most 16
  rows) and 17-63-row passes keep their kernels. Shared by every
  `attention.gdn` model; KDA (vector gates) is not admitted.
- **Numerics (part 2).** Every product operand (q, k, the state, R, the
  deltas, P, T diag(beta)) enters as a BF16 pair, hi = bf16(x) and lo =
  bf16(x - hi), each product as three MMAs (al bh + ah bl + ah bh); v enters
  R in F32, read per element instead of staged. The decays, A and T stay
  F32. Shared memory fits 99 KB by reuse: k's pair for the chunk; q's pair
  until the state's products, then T and P's pair (P's accumulators wait in
  registers across that barrier); A, then Tu's pair. NMSE about 6e-11
  against the FP64 recurrence (unit test, bound 2e-10: whole, 1-row and
  63-row last chunks, weak and strong decay, zero and nonzero state; GB10
  and sm_86 alike). The F32 state encoding default (Q35-C8) is unchanged.
  Part 1's BF16-operand kernel (NMSE 1.6e-5) is replaced, not kept as a mode.

## Precision (part 2)

Real activations: `precision/dump.patch` (a diagnostic, not landed) wrote
the chunked kernel's operands and outputs of single calls of Qwen3.8-27B
EXL3 4.0's 8,192-ID prefill (two 4,096-row passes; spark-b, `gdnp2-dump2b`):
layers 20 (first pass, zero state), 20 and 47 of the second pass (calls 68,
95; nonzero state). Mean log decay -0.11 to -0.34, the weakest -6e-8; mean
beta 0.35-0.47. `precision/gdn_emu.cc` runs the kernel's algorithm on a
dump in F32 with each operand where it enters a product kept F32 or rounded,
against the FP64 token recurrence (every fourth head; its all-BF16 variant
reproduces the dumped kernel's output, 4.011e-6 against 4.007e-6). NMSE of
the attention / the final state, layer 20 of the second pass (the other
two layers agree within 30%):

| Variant | attention | state |
| --- | --- | --- |
| F32 lanes recurrence | 2.0e-13 | 3.1e-12 |
| part 1 kernel (all BF16; dumped) | 4.0e-6 | 5.2e-6 |
| only one operand BF16: T diag(beta) / q in S^T Q^T / v / S in S^T Q^T | 7.9e-7 / 5.8e-7 / 5.6e-7 / 5.2e-7 | 1.1e-6 / 0 / 1.3e-6 / 0 |
| only one: P / R / deltas in O / q in P / k in P / k in update / k in A / S in S^T K^T / k in S^T K^T | 4.1 / 4.0 / 3.9 / 2.0 / 1.2 / 0.9 / 0.5 / 0.6 / 0.2 e-7 | 0 / 12 / 0 / 0 / 0 / 7.7 / 1.4 / 0.6 / 0.4 e-7 |
| the state's two products as pairs (S only) | 3.6e-6 | 5.1e-6 |
| every operand TF32, v F32 | 5.7e-8 | 5.1e-8 |
| every operand a BF16 pair, v F32 | 8.0e-12 | 9.4e-12 |

No operand dominates: the BF16 error is the sum of a dozen comparable
roundings (the residual R = v - S^T k does not cancel enough to make the
state's rounding special), so only rounding every operand finer recovers
the F32 path; TF32 would still sit 300x above it. The landed kernel takes
every operand as a pair. Its own output on the same dumps (the bench's
`GDN_BENCH_DUMP` mode, spark, `gdnp2-prec1`): attention 3.9e-11, state
1.7e-10 against FP64 (1.8-2.7e-11 against the lanes kernel); the dropped
al bl terms and fast-math exponentials account for the gap to the
emulator's 8e-12.

## Operator screen (`llmp_gdn_chunked_bench`, spark `--gpu`)

Qwen3.8-27B's shape, 7 alternated samples of 10 launches, ms a launch
(min-max), lanes / chunked at the medians (worst pair). Part 1's BF16
kernel (`gdnp-screen1`) and the landed pairs kernel (`gdnp2-screen3`, after
`prereg-2.json`); every count wins with disjoint ranges in both, so the
threshold stays 64:

| Tokens | lanes | BF16 (part 1) | ratio | pairs (landed) | ratio |
| --- | --- | --- | --- | --- | --- |
| 64 | 0.049-0.050 | 0.021-0.022 | 2.24 (2.22) | 0.027-0.028 | 1.77 (1.75) |
| 128 | 0.093-0.099 | 0.034-0.037 | 2.60 (2.51) | 0.047-0.057 | 1.90 (1.63) |
| 256 | 0.185-0.202 | 0.078-0.091 | 2.33 (2.04) | 0.101-0.121 | 1.82 (1.53) |
| 512 | 0.373-0.397 | 0.200-0.209 | 1.88 (1.79) | 0.223-0.262 | 1.66 (1.42) |
| 1,024 | 0.722-0.753 | 0.360-0.364 | 2.05 (1.99) | 0.415-0.452 | 1.73 (1.60) |
| 2,048 | 1.422-1.480 | 0.669-0.734 | 2.15 (1.94) | 0.757-0.818 | 1.88 (1.74) |
| 4,096 | 2.839-2.976 | 1.301-1.370 | 2.14 (2.08) | 1.443-1.521 | 1.99 (1.87) |

(lanes ranges are screen3's; screen1's agree within 3%.) The pairs triple
the MMAs but cost 10-25%: half of a chunk is its loads (a clock64 phase
profile on GB10). FlashInfer's kernel takes 0.713 ms at 4,096 tokens: ours
is 0.49x of it, with F32 inputs and loads not overlapped with the products.

## Quality (F17's gate, chunk 512)

Distances to the BF16 truth (mean |dNLL| / hard mismatches / |PPL delta| %,
`truth_verdict.py`). Part 1 compared against F17's lanes dumps, made on an
older main; main `d9d91f90` measured the same day is further from the truth
than those (FP8 depth 0.0726 / 11 / 0.239 against 0.0586 / 5 / 0.107; the
drift is main's own: its refbuild has none of this slice), so part 2 compares against main
measured fresh, with main's own arms (prefill chunk 64, 512 twice
(identical), 2,048) as its run variance. Spark `gdnp2-q2`, `gdnp2-q3`
(FP8); spark-b `gdnp2-q1`, `gdnp2-q2b`, `gdnp2-q4b` (EXL3 4.0):

| Key, phase | pairs (landed) | BF16 (part 1) | main d9d91f90 | main's arms | reference | spread (prereg-2) | pairs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fp8 depth | 0.0727 / 18 / 0.072 | 0.0727 / 13 / 0.114 | 0.0726 / 11 / 0.239 | 0.0723-0.0739 / 11-13 / 0.233-0.239 | vLLM 0.0754 / 17 / 0.131 | 0.0668 / 12 / 0.0909 | pass |
| fp8 short | 0.0584 / 2 / 0.556 | 0.0583 / 0 / 0.426 | 0.0601 / 2 / 0.327 | 0.0569-0.0601 / 1-2 / 0.145-0.327 | vLLM 0.0630 / 0 / 0.346 | 0.0549 / 1 / 0.6855 | pass |
| exl3-4 depth | 0.1049 / 63 / 0.637 | 0.1050 / 66 / 0.636 | 0.1049 / 63 / 0.646 | 0.1048-0.1049 / 62-63 / 0.636-0.649 | ExLlamaV3 0.1049 / 65 / 0.630 | 0.0069 / 1 / 0.013 | pass |
| exl3-4 short | 0.0843 / 8 / 0.851 | 0.0844 / 8 / 0.831 | 0.0843 / 8 / 0.868 | 0.0840-0.0843 / 8 / 0.854-0.868 | ExLlamaV3 0.0841 / 8 / 0.817 | 0.0053 / 0 / 0.0224 | pass |

The pairs kernel passes all 12 cells (distance <= main's + spread). On EXL3
4.0 it is main to the fourth decimal on mean and hard, and closer on PPL;
on FP8 the cells move within main's own arm variation and vLLM's self-pair
(FP8's own arithmetic dominates: the hard count moves 11 -> 18 at depth
with a recurrence 5 orders of magnitude closer to FP64 than part 1's). Part
1's BF16 kernel, gated the same way, fails one cell (EXL3 depth hard 66 >
63 + 1), so the fix is what lands it.

## Gate

`gate.sh` (a copy of ../m35-fp8p/gate.sh with KEY and NO_REF): this tree
against main's refbuild on the same imports, 3 rounds rotating arm order,
page cache dropped per arm; tok/s, median (min-max). Part 2 (landed pairs
kernel, against main `d9d91f90`, no reference arm; `prereg-2.json`):
`gate2-summary-fp8.json` (spark, `gdnp2-gate-fp8`),
`gate2-summary-exl3-4.json` (spark-b, `gdnp2-gate-exl3b`). Part 1 (BF16
kernel against main `5739f804`, with vLLM's arm on FP8):
`gate-summary-fp8.json` (`gdnp-gate-fp8`), `gate-summary-exl3-4.json`
(`gdnp-gate-exl3`).

| Cell | pairs (part 2) | main d9d91f90 | pairs / main | BF16 / main (part 1) | vLLM (part 1) |
| --- | --- | --- | --- | --- | --- |
| FP8 8K prefill | 1,752.7 (1,752.1-1,763.1) | 1,726.8 (1,724.4-1,727.5) | **1.015** | 1.026 | 2,198.7 |
| FP8 C1 / C2 / C4 | 7.89 / 15.48 / 27.58 | 7.89 / 15.46 / 27.52 | 1.000 / 1.001 / 1.002 | 0.996 / 1.000 / 1.001 | 7.79 / 15.67 / 30.27 |
| EXL3 4.0 8K prefill | 1,048.9 (1,047.5-1,050.8) | 1,040.0 (1,037.6-1,040.4) | **1.009** | 1.015 | |
| EXL3 4.0 C1 / C2 / C4 | 15.42 / 29.17 / 54.79 | 15.43 / 29.09 / 54.59 | 0.999 / 1.003 / 1.004 | 0.999 / 1.000 / 0.999 | |

Decode ranges: FP8 C1 7.88-7.89 both arms; EXL3 C1 15.42-15.47 against
main's 15.36-15.50 (every decode median within or above main's range).

- **Speed-feature rule.** Prefill gains with disjoint ranges on both formats
  but below 1.05x end to end; the operator is 1.7-2.0x with disjoint ranges,
  so it lands as a paper cut (owner, 2026-11-16); no cell regresses. The
  pairs give back about a third of part 1's end-to-end gain (FP8 8K 1.026 ->
  1.015x), the price of matching main's quality.
- **Saved time.** FP8 8K prefill 4.744 -> 4.674 s (8,192 / tok/s; -70 ms of
  the census's 281 ms of lanes). FP8 prefill is 0.797 of vLLM's part-1
  number.

## Part 3 (GDNP2, 2026-11-20): the convolution in the recurrence's loads

`prereg-3.json` (before any screen, dump or gate). A round-1 planner
fusion, `gdn_chunk` (src/planner/fusions.cc `GdnChunkMatch`; shared by every
`attention.gdn` model and format), turns one owner's prefill as round 0
leaves it (llmp.gdn.conv, its q/k/v views, the key-grouped Cont/Repeat/
Reshape, kGatedDeltaNet) into `kGdnChunk` at the recurrence, the history and
its store moved after it. `llmp.gdn.chunk` is `GdnChunkedKernel<8, F32 |
BF16 rows>`: the chunked kernel whose load phase computes llmp.gdn.conv's
arithmetic (the 4-tap chain, SiLU, the q and k L2 norms in rms_norm's float4
order: a warp eight tokens, a lane four channels, the window in registers)
and reads key heads in place, so neither the convolution's F32 output (336 MB
a 4,096-row call) nor the repeated heads are written. v's convolution is
staged in the chunk's rows of the head's own attention output and read
back by the thread that overwrites each element (reading v's taps
per element instead, part 3's first try, was 0.84x on the RTX 3080 Ti:
80 serialized loads a thread). Selected from 64 rows on GB10 only (a
speed-only fusion; sm_86 is unscreened). Tiled, it is bit for bit
llmp.gdn.conv then llmp.gated_delta_net.chunked (unit test; the screen's
`differing` 0 at every count); against FP64 NMSE 4.4e-11 to 4.5e-11
(F32 and BF16 rows, tiled and key-grouped, 64 to 1,000 tokens; bound 2e-10).

Operator screen (`llmp_gdn_chunk_bench`, spark-b `--gpu`, `gdnp2-screen1`;
7 alternated samples of 10 launches, ms a launch, ratio at the medians and
worst pair). The unfused arm has no repeat (tiled views), a lower bound of
the key-grouped graph:

| Tokens | conv + chunked | chunk | ratio |
| --- | --- | --- | --- |
| 64 | 0.045-0.047 | 0.031-0.033 | 1.38 (1.35) |
| 128 | 0.092-0.117 | 0.055-0.071 | 1.76 (1.31) |
| 256 | 0.218-0.227 | 0.114-0.152 | 1.83 (1.44) |
| 512 | 0.411-0.453 | 0.268-0.307 | 1.52 (1.34) |
| 1,024 | 0.765-0.830 | 0.458-0.508 | 1.73 (1.51) |
| 2,048 | 1.483-1.545 | 0.828-0.908 | 1.83 (1.63) |
| 4,096 | 2.898-2.980 | 1.628-1.684 | 1.77 (1.72) |
| 8,192 | 5.926-5.956 | 3.084-3.246 | 1.84 (1.83) |
| 4,096 BF16 rows | 2.540-2.664 | 1.600-1.630 | 1.61 (1.56) |
| 4,096 key-grouped | 2.909-3.005 | 1.648-1.681 | 1.78 (1.73) |

Every count wins with disjoint ranges, so the threshold stays 64.

Quality (`prereg-3.json`): F17's native dumps (chunk 512) of this tree and
of main's refbuild (9eb182ab; main 13203745 adds only approvals.cc), the
same day and imports, compared row by row (`same_dumps.py`): FP8 (spark,
`gdnp2-q-fp8`) and EXL3 4.0 (spark-b, `gdnp2-q-exl3b`), depth (9,215
rows) and short (1,023): 0 differing rows in all four, so every distance
to the BF16 truth is main's (part 2's table) and the 12 cells pass.

Speed gate (`gate.sh`, NO_REF, 3 rounds rotating arm order, the same
imports, against main's refbuild 9eb182ab; tok/s, median (min-max)):

| Cell | GDNP2 | main | GDNP2 / main |
| --- | --- | --- | --- |
| FP8 8K prefill | 1,913.3 (1,907.1-1,914.2) | 1,758.9 (1,755.8-1,759.7) | **1.088** |
| FP8 C1 / C2 / C4 | 7.87 / 15.49 / 27.60 | 7.88 / 15.49 / 27.55 | 0.999 / 1.000 / 1.002 |
| EXL3 4.0 8K prefill (rerun) | 1,100.1 (1,097.3-1,102.6) | 1,047.5 (1,046.8-1,050.1) | **1.050** |
| EXL3 4.0 8K prefill (first) | 1,097.2 (1,094.6-1,099.1) | 1,049.4 (1,046.5-1,053.6) | 1.046 |
| EXL3 4.0 C1 / C2 / C4 (rerun) | 15.30 / 28.98 / 54.48 | 15.30 / 28.94 / 54.37 | 1.000 / 1.001 / 1.002 |

FP8: `gate3-summary-fp8.json` (spark, `gdnp2-gate-fp8`); decode ranges
within or above main's (C1 7.87-7.88 against 7.81-7.89). EXL3 4.0:
`gate3-summary-exl3-4.json` (spark-b, `gdnp2-gate-exl3b`) had C1 and C2
medians below main's minimum (15.29 against 15.32-15.40, 28.92 against
29.02-29.08; the new arm's ranges were wide, 15.13-15.32 and 28.33-29.02),
so per the prereg's decision tree both arms were rerun once
(`gate3-summary-exl3-4-rerun.json`, `gdnp2-gate-exl3c`): every decode
median within or above main's range (C1 15.29-15.32 against 15.28-15.31).
Decode plans do not change (gdn_chunk needs 64 rows of one owner).

- **Speed-feature rule.** FP8 8K prefill 1.088x with disjoint ranges
  (>= 1.05x outright); EXL3 4.0 1.046x and 1.050x, disjoint both times,
  with the operator 1.35-1.84x disjoint at every count: a paper cut on
  EXL3 by the prereg. No cell regresses.
- **Saved time.** FP8 8K prefill 4.657 -> 4.281 s (-376 ms; the census's
  conv and repeats were 256 ms, the rest the convolution output's and the
  repeats' reads in the recurrence). FP8 prefill is now 0.870 of vLLM's
  part-1 number (2,198.7).


## Part 4 (GDNP3, 2026-11-20): the gated norm in the recurrence, the gate products as one kernel

`prereg-4.json` (written after the kernel epilogue, the fusions and their
unit and planner tests, before any screen, dump or gate). Two planner
fusions on the layer's remaining 130 ms norm-gate and 94 ms of alpha/beta
conversion, GEMMs and gate chains (census above; Qwen3.8-27B FP8 8K).

**`gdn_chunk_gate`** (round 2; src/planner/fusions.cc): a `gdn_chunk` node
whose attention only `gdn_norm_gate` reads becomes `llmp.gdn.chunk` with
`GdnChunkParams::gate` (1 sigmoid, 2 SiLU) and the norm's z and weight as
sources 6 and 7, emitted at the norm (the history and state stores follow).
`GdnChunkedKernel<8, rows, kGate>` takes the per-token sum of squares from
the O accumulators (shuffles over the warp's 16 columns, 2 KB of shared
memory over the 8 warps) and writes `rms * o * w * gate(z)` in the
attention's F32 place; for BF16 z (kGate 2) it prefetches the next chunk's z
rows into L2 (1.16x -> 1.32x at 4,096 rows; for F32 z it lost, 1.25x ->
1.17x, so F32 z is read without it). Not where the norm writes MXFP8 rows
(`llmp.gdn.norm_gate`'s own fold). GB10, from `kGdnChunkGateRows` = 1,024
rows. The gated output is against FP64 NMSE <= 2e-10 (F32 and BF16 z, every
token count; unit test `GdnChunkIsTheConvolutionAndChunkedRecurrence`),
the state bit for bit the ungated node's.

**`gdn_gate_products`** (round 0, before `gdn_gates`): the alpha and beta
products of one input (x rounded to the weights' 16-bit type on load, as the
BF16 conversion and GGML's F16 product do) with `llmp.gdn.gates`'
arithmetic become `llmp.gdn.gate_products`, `mma.sync` m16n8k16 with F32
accumulation, 32 rows a CTA, all 2 x heads columns. GB10, F32 x, k a
multiple of 128, heads a multiple of 4 up to 64, from `kGdnGateProductsRows`
= 1,024 rows (below, the unfused path wins). Decay and beta NMSE <= 1e-10
against FP64 over the same rounded operands (unit test
`GdnGateProductsAreTheProductsAndTheirGates`). F16 weights only by default
(below).

Operator screens (spark `--gpu`, 7 alternated samples of 10 launches, ms a
launch, ratio of medians, worst pair in brackets; `llmp_gdn_chunk_bench
--gate`, `llmp_gdn_gate_products_bench`):

| Tokens | chunk + norm-gate | gated chunk | ratio | BF16 + 2 GEMMs + gates | gate products | ratio |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | | | | 0.013 | 0.066 | 0.20 |
| 16 | | | | 0.022 | 0.076 | 0.29 |
| 64 | 0.041 | 0.038 | 1.08 (1.02) | 0.018 | 0.080 | 0.22 |
| 128 | 0.082 | 0.073 | 1.12 (0.75) | 0.021 | 0.080 | 0.26 |
| 256 | 0.214 | 0.192 | 1.12 (0.95) | 0.030 | 0.080 | 0.37 |
| 512 | 0.398 | 0.344 | 1.16 (1.00) | 0.051 | 0.082 | 0.62 |
| 1,024 | 0.789 | 0.632 | 1.25 (1.14) | 0.168 | 0.134 | 1.25 (1.01) |
| 2,048 | 1.522 | 1.262 | 1.21 (1.17) | 0.378 | 0.275 | 1.38 (1.24) |
| 4,096 | 2.964 | 2.536 | 1.17 (1.14) | 0.931 | 0.589 | 1.58 (1.48) |
| 8,192 | 6.001 | 5.167 | 1.16 (1.11) | 1.904 | 1.100 | 1.73 (1.71) |
| 4,096 BF16 z | 2.831 | 2.149 | 1.32 (1.26) | | | |

F16 weights (EXL3's checkpoints), the unfused arm GGML's own path
(`llmp_gdn_gate_products_bench --f16`: two `ggml_mul_mat` calls over F16
weights and F32 x through its cuBLAS path, the F16 conversion of x inside
each, then `llmp.gdn.gates`), spark-b `--gpu` `gdnp3-fin-f16`, 3 invocations
of 7 alternated samples (21 a arm); ms a launch, medians (min-max), ratio of
medians, worst pair (unfused min over fused max) in brackets:

| Tokens | F16 converts + 2 products + gates | gate products | ratio |
| --- | --- | --- | --- |
| 1,024 | 0.280 (0.268-0.325) | 0.134 (0.110-0.174) | 2.09 (1.54) |
| 2,048 | 0.692 (0.675-0.714) | 0.285 (0.275-0.340) | 2.43 (1.99) |
| 4,096 | 1.484 (1.459-1.545) | 0.580 (0.576-0.647) | 2.56 (2.26) |
| 8,192 | 3.018 (2.983-3.081) | 1.059 (1.052-1.121) | 2.85 (2.66) |

Every selected count is at least 1.05x with disjoint ranges (the F16
arm's unfused path is slower than the BF16 one's, the census's 2.48x), so
F16's threshold stays 1,024 rows. Fused against unfused NMSE <= 2e-12.

Counts below 1,024 either overlap (the norm-gate: worst pairs 0.75-1.02) or
lose (the products: a 0.08 ms floor of the tile loop against 0.018-0.05 ms
of the BF16 conversion and two small GEMMs), so both fusions select from
1,024 rows (the prereg's rule: the smallest count from which every count
wins with disjoint ranges). Fused against unfused agree to NMSE 2.5e-15 (the
gated chunk, the sum of squares in the accumulators' order) and 5e-13 to
4e-12 (the products). A probe on the RTX 3080 Ti (sm_86, 4,096 rows) measured
the products 1.88x; sm_86 was screened later (GDN86, `../m35-gdn86/README.md`).

Census (nsys, one warm 8,192-ID prefill, `census.sh`; spark FP8
`nsys-q38-27b-fp8-native-8192-{main,cand}`, spark-b EXL3 4.0
`nsys-q38-27b-exl3-4-native-8192-{main,cand}`; ms over 96 GDN layers):

| | main | candidate |
| --- | --- | --- |
| FP8: chunk + `GdnNormGateKernel` | 159.5 + 130.3 = 289.8 | 239.9 (1.21x) |
| FP8 (BF16 weights): `Bf16Kernel` 52.4 + 2 x 96 BF16 GEMMs 40.4 | 92.8 | 62.4 (1.49x) |
| FP8 prefill busy (segment 4) | 4,156.3 | 4,074.5 (-82) |
| EXL3 4.0: chunk + `GdnNormGateKernel` | 159.3 + 129.7 = 289.0 | 241.5 (1.20x) |
| EXL3 4.0: F16 converts 105.0 (192) + wmma GEMMs 40.1 (192) + gate chains 1.1 | 146.2 | 59.0 (2.48x) |
| EXL3 4.0 prefill busy (segment 4) | 7,332.3 | 7,138.0 (-194) |

The EXL3 census (`gdnp3-census-exl3`) ran on the build before the final
BF16-only prefetch (F32 z had the L2 prefetch, which screened slower), so
its chunk figure is a little above the landed kernel's. F16 gate products
therefore meet the prereg's rule (>= 1.05x the parts they replace; 2.48x)
and stay selected.

Quality (`prereg-4.json`; F17's native dumps, chunk 512, this tree and
main's refbuild `7a39e308` (add026bc) the same day on the same imports;
mean |dNLL| / hard mismatches / |PPL delta| % against the BF16 truth;
spread from `prereg-2.json`; FP8 `gdnp3-q-fp8`, EXL3 `gdnp3-q-exl3`).
Both fusions were on (BF16 gate products included) in these dumps; no row
equals main's (the sums of squares and the products round differently):

| Key, phase | candidate | main | main + spread | |
| --- | --- | --- | --- | --- |
| fp8 depth | 0.0734 / 14 / **0.267** | 0.0727 / 18 / 0.072 | 0.1395 / 30 / 0.163 | **fails** (|PPL delta|) |
| fp8 short | 0.0594 / 1 / 0.368 | 0.0584 / 2 / 0.556 | 0.1133 / 3 / 1.242 | pass |
| exl3-4 depth | 0.1049 / 64 / 0.637 | 0.1049 / 63 / 0.637 | 0.1118 / 64 / 0.650 | pass |
| exl3-4 short | 0.0839 / 8 / 0.845 | 0.0843 / 8 / 0.851 | 0.0896 / 8 / 0.873 | pass |
| fp8 depth, chunk 4,096 (supplement) | 0.0712 / 12 / 0.160 | 0.0716 / 12 / 0.314 | | closer to the truth |

The FP8 depth cell fails the prereg's bound (0.267 > 0.163) by
the decision tree: the cell's pattern is not selected by default. FP8's
checkpoint is the only user of the BF16 gate products (EXL3's are F16), so
`AcceptsGdnGateProducts` declines BF16 weights; F16 passes every cell
(EXL3 4.0 is main to the fourth decimal on mean and hard). Main's own
|PPL delta| on this cell has moved between sessions and chunk sizes with
no change of its own (0.239 at d9d91f90 and chunks 64-2,048 in prereg-2's
controls, 0.072 today at 512, 0.314 at 4,096), so a 3.7x change of a
per-mille measure on one cell is plausibly run-to-run variance that the
prereg's spread (the reference's self-pair) does not capture. The supplementary 4,096-chunk cell has the
candidate at 0.160 against main's 0.314 (a candidate closer to the truth
passes under rule 11). Not claimed as a pass: BF16 gate products stay
declined until a prereg uses main's own chunk arms as the spread (open item
below). **The final tree.** Those dumps were taken before the selection
threshold went from 64 to 1,024 rows (so the fusions ran at the 512-row
chunks and no row equals main's), and with BF16 gate products on. At the
final policy a chunk of 512 rows reaches neither fusion: the final tree's
FP8 dumps at chunk 512 (`gdnp3-q2b-fp8`, depth and short) are bit for bit
main's (0.0727 / 18 / 0.072 and 0.0584 / 2 / 0.556). The cells that
exercise the final policy are chunk 4,096 (depth rows reach the fusions;
short prompts are under 1,024 rows and are bit for bit main's), the
rebased tree against main's refbuild the same day (`gdnp3-q5-fp8`, spark;
`gdnp3-q5-exl3`, spark-b):

| Key, phase (chunk 4,096) | candidate | main | main + spread | |
| --- | --- | --- | --- | --- |
| fp8 depth (gated norm only) | 0.0728 / 14 / 0.135 | 0.0716 / 12 / 0.314 | 0.1384 / 24 / 0.405 | pass (PPL closer to the truth) |
| fp8 short | identical to main: 0.0563 / 1 / 0.260 | | | pass |
| exl3-4 depth (both fusions) | 0.1048 / 62 / 0.647 | 0.1048 / 63 / 0.645 | 0.1117 / 64 / 0.658 | pass |
| exl3-4 short | identical to main: 0.0840 / 8 / 0.843 | | | pass |

Not isolated: whether BF16 gate products alone caused the failing chunk-512
cell (that dump carried both fusions); the BF16 products stay declined.

Speed gate (`gate.sh` NO_REF, 3 rounds rotating arm order, page cache
dropped per arm, this tree against main's refbuild `7a39e308` (add026bc) on
the same imports; tok/s, median (min-max); `gate4-summary-*.json`):

| Cell | candidate | main | candidate / main |
| --- | --- | --- | --- |
| FP8 8K prefill | 1,932.5 (1,931.9-1,943.3) | 1,906.8 (1,900.1-1,915.3) | **1.013** |
| FP8 C1 / C2 / C4 | 7.92 / 15.60 / 27.67 | 7.94 / 15.61 / 27.67 | 0.997 / 0.999 / 1.000 |
| EXL3 4.0 8K prefill | 1,120.8 (1,119.9-1,135.4) | 1,103.0 (1,097.8-1,103.4) | **1.016** |
| EXL3 4.0 C1 / C2 / C4 | 15.45 / 29.17 / 54.78 | 15.48 / 29.21 / 54.77 | 0.998 / 0.999 / 1.000 |

FP8: `gate4-summary-fp8.json` (spark, `gdnp3-gate-fp8`; BF16 gate products
declined, so only the gated norm runs); EXL3 4.0: `gate4-summary-exl3-4.json`
(spark-b, `gdnp3-gate-exl3b`; both fusions). Decode ranges: FP8 C1 7.92-7.95
against main's 7.93-7.94 (the new median 0.01 tok/s below main's minimum, so
the prereg's rerun of both arms,
`gate4-summary-fp8-rerun.json`, `gdnp3-gate-fp8b`: C1 7.94 (7.90-7.94)
against main's 7.92 (7.92-7.95), C2 15.61 against 15.60, C4 27.73 against
27.71, prefill 1,930.8 (1,929.2-1,932.0) against 1,908.3 (1,899.4-1,911.2),
1.012x: within range); EXL3 C1 15.44-15.53 against
15.37-15.68, C2 29.09-29.26 against 29.15-29.59, C4 54.73-54.85 against
54.67-55.28 (medians within main's ranges).

- **Speed-feature rule.** Both prefills are disjoint gains but below 1.05x
  (FP8 1.013x and 1.012x on the rerun, EXL3 1.016x), so the change lands as a paper cut: the
  operators are >= 1.05x with disjoint ranges at every selected count
  (norm-gate 1.14-1.25x worst pair, gate products 1.01-1.71x worst pair at
  1,024-8,192 rows with 1.25x-1.73x medians; the census 1.20-1.21x and 2.48x),
  the prefill median is above main's maximum on both formats, and no decode
  cell is below main's range. Nothing is selected below 1,024 rows, where it
  loses.
- **Saved time.** 8K prefill FP8 4.296 -> 4.239 s (-57 ms of the
  census's 130 ms norm-gate; the BF16 products are declined), EXL3 4.0
  7.427 -> 7.309 s (-118 ms; the census -194 ms). Smaller than the
  census because the epilogue's cost lands inside the recurrence.

Checks (this tree, spark-native, builds `gdnp3-build4` on both Sparks):
the tree rebased on main `0ad8b5a3` (NV4P-GLIM, import-time F32 widening
of norm scales and per-channel parameters, which also reach GDN's
`dt_bias`, `a` and norm weights; both are F32 operands the fusions accept),
built and checked on both Sparks after the gates. Spark `gdnp3-final-a`
and spark-b `gdnp3-final-b`: the shared `-LE 'models|timing'` set, 5,140
passed of 5,140 run on each (one test skipped, `MediaDecode.CoreProfile
RefusesByNameAndKeepsPngAndJpeg`, by its own `media::Available()` guard in
the full-profile build); spark `gdnp3-models3` (`-L models -LE models-large
-R 'Qwen38|qwen3_8|Ornith|Qwen35|Qwen36'`, `--gpu-functional`): 20 of 20
passed, none skipped (spark-b `gdnp3-models-b` 20 of 20 with some cases
skipped for checkpoint files only spark holds). The speed gates and quality
dumps ran on the base `add026bc` tree (build `gdnp3-build4`, the same
sources as the rebased tree's GDN code) with the old imports; the rebase
changes no kernel or planner code, but a re-import (NV4P-GLIM widens
norm scales) is not gated here. `tests/unit/ggml_lower_qwen38_test.cc`
(counts `kGdnChunk`) passed in the shared set.

**Preregistration deviations and scope (review, 2026-11-20).**

- `prereg-4.json`'s bisection (disable each pattern before selecting, to
  attribute a failing quality cell to one fusion) was not done, and BF16 gate
  products were declined by assumption (the failing chunk-512 cell carried
  both fusions, so which one failed is unknown). Under the final policy
  (1,024-row selection) the preregistered chunk-512 cells reach neither
  fusion, so they no longer test them; the post-hoc chunk-4,096 cells are the
  substitute evidence: FP8 0.0728 / 14 / 0.135 against main + spread
  0.1384 / 24 / 0.405 (passes every metric), EXL3 4.0 passes as tabled.
- "main" in the `gdnp3-q5-*` cells is refbuild `7a39e308`, built at
  `add026bc`; `0ad8b5a3` (NV4P-GLIM) changes no `src/kernels`, `src/planner`
  or `src/ir` code, so the rebased tree's GDN code is the gated tree's.
- **Gated norm scope.** `gdn_chunk_gate` fires only where one owner is alone
  in the wave: the layer (gdn.cc:441) concatenates several owners' rows
  before the norm, so batched prefill waves keep `llmp.gdn.norm_gate` and
  get no gain. `GdnChunkGateMatch` also declines whenever any `kPrepare`
  reads the norm through reshapes (Q8_1 and other quantized activations keep
  the unfused norm), so it is not "every format". Unit test
  `GatedNormFusesOnlyForOneOwnerAloneWithEnoughRows` pins which waves fuse.
- **Wave composition.** Both fusions select on the wave's total rows
  (`kGdnChunkGateRows`, `kGdnGateProductsRows`), so a request's arithmetic
  (rounding of the sum of squares and the products) depends on what else is
  in the wave. That is reproducible at a fixed composition; composition
  dependence in general is I2-class, not a leak (owner, 2026-11-20; RE-087).

## Open

- **sm_86.** llmp.gdn.chunk is selected on GB10 only. On the RTX 3080 Ti
  a probe (not a gate) measured it 1.05-1.06x the unfused pair at 512 and
  4,096 rows without the repeats; screen it there (64-8,192) before
  selecting it.
- **Partitioning.** kGdnChunk is `kWhole`; it needs kGatedDeltaNet's head
  split before M4's tensor parallelism.
- **Load overlap and BF16 inputs.** Half of a chunk is its load; FlashInfer
  (BF16 inputs, TMA, warp-specialized) is 1.8x faster. The fused kernel
  uses 253 of 255 registers, so a chunk-ahead register prefetch spills
  (part 3 tried hoisting v's taps: 0.69x on the RTX 3080 Ti); cp.async staging needs shared
  memory the pairs already use.
- **Composition dependence.** gdn_chunk_gate and gdn_gate_products select on
  the wave's total rows, so a request's arithmetic varies with wave
  composition (reproducible at a fixed one). By the owner's 2026-11-20 ruling
  (RE-087) that is I2-class composition dependence, not a leak; slice XLEAK's
  general fix was not taken. Revisit these two selections with plan.md I2's
  batch-invariant mode.
- **BF16 gate products** (FP8 checkpoints) are declined (part 4's FP8
  depth |PPL delta| cell): a new prereg that takes main's own chunk arms
  (chunks 64, 512, 2,048, 4,096, repeated) as the variance, then a
  re-gate; the census says 92.8 -> 62.4 ms at 8K.
- **sm_86.** `gdn_chunk`, `gdn_chunk_gate` and `gdn_gate_products` are
  GB10 only; the gate products probe (4,096 rows) was 1.88x on the RTX 3080
  Ti. Screen all three there before selecting.
- **Pair cost.** The pairs triple the MMAs (10-25% of the operator). Pairs
  only where measured necessary is not available (every operand
  contributes; "Precision"), but overlapping the loads with the products
  would hide most of it.
- **Local-memory tables.** The 80 B of stack in the kernel is the tile map
  (`kMt`/`kNp`) indexed by warp; arithmetic indices would drop it (speed
  only).
