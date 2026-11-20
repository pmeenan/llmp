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
- **Norm-gate** (130 ms, F32 in and out) and the alpha/beta products' BF16
  conversion (53 ms) plus GEMMs (41 ms): candidates for the same layer.
- **Pair cost.** The pairs triple the MMAs (10-25% of the operator). Pairs
  only where measured necessary is not available (every operand
  contributes; "Precision"), but overlapping the loads with the products
  would hide most of it.
- **Local-memory tables.** The 80 B of stack in the kernel is the tile map
  (`kMt`/`kNp`) indexed by warp; arithmetic indices would drop it (speed
  only).
