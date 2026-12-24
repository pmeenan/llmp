<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Muse Glimmer 1.5 BF16 with DFlash-2, Pre-M4 B6

The B5 phase ratios identified slow cells. They did not isolate the cost of
a particular GEMM or establish the bandwidth of a multi-request verify from
a single-row measurement. B6 tests those hypotheses on spark-b, starting
from `7269fef7e`. All operator timings below are effective weight bytes per
second. Cache hits can take this above sustainable DRAM bandwidth.

## Operator measurements

The scratch harness uses CUDA events, four warmups and the median of three
samples, with four products per sample (one for the vocabulary projection).
Job `b6sweep` alternated three pairs of the B5 operator binary and B6
candidate linked against the B5 libraries with replacement GGML objects.
The harness exercised M = 9, 16, 17, 32, 48, 64, 96, 192, 255, K = 6656
and 19968, N = 4096, 6656, 19968 and 202048, BF16 and F32 activations.
The F32 path rejected K = 19968, N = 202048 for its 32-bit indexing limit
in both MMF and cuBLAS validation. Each arm therefore has 135 cases.
The real vocabulary projection uses K = 6656. F32 above M = 16 uses
the existing cuBLAS route. Selected medians in GB/s follow.

| K | N | M | Activation | B5 | Compact candidate |
| ---: | ---: | ---: | --- | ---: | ---: |
| 6656 | 4096 | 9 | F32 | 256.4 | 270.0 |
| 6656 | 6656 | 9 | F32 | 247.5 | 257.4 |
| 6656 | 6656 | 16 | BF16 | 260.9 | 258.9 |
| 6656 | 6656 | 32 | BF16 | 253.1 | 255.0 |
| 6656 | 6656 | 64 | BF16 | 240.4 | 248.3 |
| 6656 | 19968 | 16 | BF16 | 231.4 | 221.0 |
| 6656 | 202048 | 16 | BF16 | 229.0 | 217.8 |
| 6656 | 202048 | 64 | BF16 | 213.3 | 211.2 |
| 19968 | 4096 | 64 | BF16 | 206.3 | 220.0 |
| 19968 | 6656 | 32 | BF16 | 212.4 | 224.9 |

The candidate missed 245 GB/s on the large products. The single-tile
F32 crossover was between 84.5 and 156 MiB of weights. B6 uses a 128 MiB
dispatch boundary for M = 9 through 16 to avoid the wide-product losses.
A separate BN = 128 screen (`b6profile`) also missed the target on the
vocabulary head. The multi-tile kernel reuses each weight panel across all
activation rows. It retains the two-stage pipeline and PDL ordering.

## Serving profile

Job `b6profile` recorded a CUDA graph node trace with Nsight Systems.
The initial prewarm prepared 94 graphs, then recorded 14 more while serving.
The canonical multi-slot warmup missed the pairs, triples and individual
slots left when requests finish at different times. After including those
combinations, `b6sweep` prewarmed 173 plans and 169 graphs in 7.15 seconds
with zero skips and zero further captures. Both runs issued 221 speculative
units, 3315 draft tokens and 376 accepted drafts. They joined 14336 rows in
four prefill steps. The runtime reported 1.12 GiB of activation workspace
within a 112.88 GiB serving budget. These smoke runs included C4 at 1K
and C2/C4 at 8K, with 48 decode tokens per request. They preceded the
single-tile crossover adjustment.

In `b6isolation`, two clean launches each joined four independent 1024-token
prompts into one 4096-row step. Reversing the three peer prompts changed
all three peer outputs and preserved the focal request's 24 generated tokens
with zero cached tokens. This is a fixed-composition isolation check. The
compact kernel test separately compares graph replay to FP64 products of
BF16 operands, including BF16-rounded F32 inputs.

## D-142 result on 2026-12-23

**NOT_QUALIFIED**. Of the 12 required cells, one was faster, ten unresolved
and one slower. The six wall measurements are cross-checks. C4 1K prefill
lost even with joining enabled. C4 8K decode reached 0.9465× with no timed
graph captures. Removing cold captures and restoring full draft depth did
not close either gap. B5's attribution of the gaps to specific kernels
and prompt splitting alone is insufficient. BF16 approvals remain unchanged.

- Runtime SHA-256 `e86c0de1d43dcfc00cf22853f6eae70b8854697427f2dba2d9cd19da7e8ec611`.
  SGLang image `llmp-sglang-reference:20261207`, digest
  `sha256:6da4641951e36ae6e834dff08830202ed8d5d45c1af041a3c6f7429eaf49c44f`.
  Target `cf64a5cf23eeb470a0ba5bd7539e8f3918fe5b0f3a7c71db6414891f35436c39`,
  drafter `a133a9f9f5c8710caaddadb021b1fec8a3eac9db14ba3471de32b7b4220fb869`.
- B5 swap harness with strict generation counts and per-arm metrics.
  Four slots, 16384 context, greedy, `ignore_eos=true`, 1-token prefill and
  129-token full requests. Decode uses 128 tokens per slot divided by the
  difference in wall times. SGLang used DFLASH, radix cache disabled,
  memory fraction 0.72. Metrics were queried outside the timed requests.
- `b6abba` completed blocks 1–4 (salts 1000–1700). The job was stopped
  after saving block 4 to avoid a timeout during block 5. No partial arm
  was used. `b6last` ran block 5 (1800, 1900) with the same runtime and
  `--load-format runai_streamer` on SGLang. Its target and drafter loaded
  in 7.76 and 0.70 seconds. Load time is excluded. The final greedy check
  passed on a near tie after 7/64 tokens (minimum margin 0), with zero
  cache violations. All timed llmp arms ran without live graph captures.
- `python3 tools/parity_gate.py --equiv-bound 0.01 bf16.json` on the five
  complete blocks. Receipt SHA-256
  `73a6f97ef889fcbb36a69b5ddf733063a7f547afb870cd2a6554aee229d5e537`.
  Raw receipts and `b6-profile.sqlite` are in `spark-b:~/llmp-b6-scratch/`.

| Cell | Ratio | 95% CI | One-sided 95% lower bound | Status |
| --- | ---: | --- | ---: | --- |
| c1_1k_prefill | 1.0928 | 1.0120–1.1801 | 1.0302 | faster |
| c1_1k_decode | 1.0984 | 0.9082–1.3285 | 0.9492 | unresolved |
| c1_1k_wall | 1.0953 | 0.9294–1.2908 | 0.9655 | unresolved |
| c1_8k_prefill | 1.0084 | 0.9764–1.0415 | 0.9837 | unresolved |
| c1_8k_decode | 1.0394 | 0.8499–1.2713 | 0.8905 | unresolved |
| c1_8k_wall | 1.0297 | 0.8943–1.1856 | 0.9241 | unresolved |
| c2_1k_prefill | 1.0096 | 0.9552–1.0671 | 0.9676 | unresolved |
| c2_1k_decode | 0.9848 | 0.8708–1.1136 | 0.8961 | unresolved |
| c2_1k_wall | 0.9880 | 0.8920–1.0943 | 0.9134 | unresolved |
| c2_8k_prefill | 0.9882 | 0.9726–1.0041 | 0.9762 | unresolved |
| c2_8k_decode | 0.9829 | 0.8253–1.1707 | 0.8595 | unresolved |
| c2_8k_wall | 0.9826 | 0.8964–1.0772 | 0.9157 | unresolved |
| c4_1k_prefill | 0.8999 | 0.8885–0.9114 | 0.8911 | slower |
| c4_1k_decode | 0.9947 | 0.9324–1.0613 | 0.9465 | unresolved |
| c4_1k_wall | 0.9781 | 0.9283–1.0305 | 0.9396 | unresolved |
| c4_8k_prefill | 0.9886 | 0.9716–1.0059 | 0.9755 | unresolved |
| c4_8k_decode | 0.9465 | 0.8298–1.0795 | 0.8556 | unresolved |
| c4_8k_wall | 0.9698 | 0.9212–1.0208 | 0.9323 | unresolved |

Round counts sum the ten timed full requests or batches per cell. Llmp
length is one plus accepted drafts per speculative unit. SGLang length
is the mean of its ten post-batch `sglang:spec_accept_length` gauge
samples, which can cover a different interval from the deltas of
`sglang:spec_verify_calls_total`.

| Cell | Llmp rounds | Llmp length | SGLang rounds | SGLang gauge |
| --- | ---: | ---: | ---: | ---: |
| c1_1k | 290 | 4.407 | 327 | 4.148 |
| c1_8k | 511 | 2.501 | 552 | 2.525 |
| c2_1k | 750 | 3.409 | 796 | 2.979 |
| c2_8k | 934 | 2.738 | 981 | 2.867 |
| c4_1k | 1487 | 3.440 | 1503 | 3.523 |
| c4_8k | 1765 | 2.901 | 1712 | 3.235 |

## GGUF sanity check

Job `b6abba` ran one swap block against `llmp-llamacpp-reference:20261207`
on Muse 1.5 Q4_K with its Q4_K drafter. Greedy passed (59/64, near tie),
cache violations were zero. Receipt `gguf.json` SHA-256
`205f2c9d5f0e495396732a887762ee928888efe07e113fc4e6d7c7c77008690c`.
All point ratios exceeded one. A single block cannot establish uncertainty.

| Cell | Prefill | Decode |
| --- | ---: | ---: |
| C1 1K | 1.4288 | 1.0467 |
| C1 8K | 1.3597 | 1.0038 |
| C4 1K | 1.2718 | 1.6951 |
| C4 8K | 1.3675 | 1.4566 |

## Checks

On spark-b, `b6cpu4` passed 46 draft schedule and 117 decoding tests.
`b6settings3` passed 49 settings, 78 spec and 239 planner tests.
`b6finalgpu` passed six GPU tests, then repeated the compact product test
under memcheck and racecheck with zero errors and zero hazards. The
`b6stack` resource dump showed STACK:0 and LOCAL:0 for all 21 compact
kernel instantiations, at most 33792 shared bytes and 104 registers.

## B6 second pass

The joined prefill frontier now includes the intermediate widths and the
row budget divided by each width. The shared activation prefix can grow
inside its VA reservation with the same admission checks as a single plan.
Private bindings still need their own lowering with different addresses.
Muse also enables owner-local attention inside joined prompt work.

### Cold operator measurements

Job `v2cold` alternated three pairs of the first B6 build and a candidate
using a maximal shared-memory carveout, streamed weight loads, ldmatrix,
narrower tiles below four waves and three stages where shared memory fit.
Each sample rotates through more than 1 GiB of distinct weights. Median
effective GB/s for BF16 input at K = 6656 follow. The two columns per
width give the first B6 build and the candidate respectively.

| N | M16 first | M16 candidate | M32 first | M32 candidate | M64 first | M64 candidate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | 217.8 | 219.8 | 205.4 | 209.4 | 206.5 | 211.7 |
| 6656 | 218.0 | 219.6 | 216.0 | 213.0 | 209.5 | 213.0 |
| 19968 | 221.7 | 217.2 | 216.0 | 216.9 | 202.4 | 204.7 |
| 202048 | 228.1 | 218.0 | 214.4 | 217.8 | 211.2 | 213.6 |

The candidate missed the operator gate and regressed the vocabulary
projection at M16. The two-stage implementation stays. With the candidate
and the workspace and attention changes, the short smoke run reported
1418.8, 1418.4 and 1419.6 prefill tokens/s for C4 1K, C2 8K and C4 8K.

Job `v2proxy` screened combined matrix widths on the candidate. At M16,
M32 and M64, two N4096 plus two N256 products divided by one N8704
product gave 1.037, 1.014 and 1.033. Two N19968 products divided by one
N39936 product gave 1.014, 1.015 and 0.986. This tests the benefit of
a larger grid with contiguous weights. It excludes sibling pointer
selection, intermediate traffic and the SwiGLU epilogue. The first profile
measured 10.3 and 18.2 microseconds for SwiGLU at 32 and 64 rows against
a pair of 1.25–1.28 ms products. No sibling or GLU fusion is enabled on
the strength of this screen.

### Unweighted normalization and rotation

The first fused implementation used one 256-thread CTA per head.
The `v2profile` trace recorded 1131 fused launches at 131072 rows,
down from 1131 separate NeoX rotations at that size. The profile
retained in `spark-b:~/llmp-b6-scratch/v2-profile.sqlite` covers
that intermediate build. At 128 channels and two heads, 4096 tokens
took 41.11 µs against 22.28 µs with two separate kernels.

The final implementation keeps the two halves of each head in registers
in one warp. Full NeoX pairs occupy one to four groups of 32 lanes each.
Job `v2finalnorm` compared separate RMS normalization and rotation against
the fused operator. Each figure is the median of three runs, each taking
the median of five ten-launch samples. The speedup across 64, 128, 192,
256 channels, 2 and 32 heads and 16, 64, 1024 and 4096 tokens ranged
from 1.10× to 5.28×. Selected timings in µs follow.

| Channels | Heads | Tokens | Separate | Fused |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 2 | 4096 | 24.62 | 8.22 |
| 128 | 32 | 64 | 6.21 | 4.06 |
| 128 | 32 | 4096 | 1215.50 | 605.95 |
| 256 | 32 | 16 | 4.45 | 4.05 |
| 256 | 32 | 4096 | 2390.45 | 1227.32 |

`v2cpu2` passed 15 policy, 179 model runner and 78 spec tests.
`v2testbuild` passed 111 lowering tests. `v2warptest` repeated the
24-token isolation check with all three peers changed and zero cache
violations. `v2finalgpu` passed seven GPU tests and repeated the two
operator tests under memcheck and racecheck with zero errors and
zero hazards. The new rotation test covers all four widths against a
double-precision calculation, both with and without output scaling.

### Five-block D-142 recheck

**NOT_QUALIFIED**. Four prefill cells were faster, one reached parity,
six phase cells were unresolved and C2 8K decode was slower. The C4 1K
prefill loss is resolved. No decode cell qualified. The C2 8K whole-request
cross-check also lost. The first launch recorded one additional verify
graph after prewarm. The aggregate logs include warmup, the greedy check
and timed runs, so this capture cannot be attributed to an individual cell.
The other five launches recorded zero additional captures. Each launch
joined at least six prefill steps.

- Job `v2abba` on spark-b with the same images, artifacts and mode as
  above, five complete swap ABBA blocks, 256 decode tokens per slot
  (257-token full request), greedy and ignore EOS. All SGLang arms used
  `--load-format runai_streamer`. Greedy matched 64/64 with zero cache
  violations. Runtime SHA-256
  `5902d3dc7854da515f7b890be1852754f4405832687b9df268f562fc72079f5f`.
- `python3 tools/parity_gate.py --equiv-bound 0.01 bf16-v2.json`
  exited 1 on the gate result. Receipt SHA-256
  `320f4a690df9f6d282c59e26448fce26cdeccf60ecf3d710e928951371c4a7e7`.
  Raw files remain in `spark-b:~/llmp-b6-scratch/`. The intermediate
  profile SHA-256 is
  `00117e8198f1790cce3442b88f79cdf4fa41e0261514240d91ee668041fe2896`.

| Cell | Ratio | 95% CI | One-sided 95% lower bound | Status |
| --- | ---: | --- | ---: | --- |
| c1_1k_prefill | 1.0267 | 0.8980–1.1737 | 0.9264 | unresolved |
| c1_1k_decode | 1.0083 | 0.9611–1.0579 | 0.9719 | unresolved |
| c1_1k_wall | 1.0090 | 0.9637–1.0565 | 0.9741 | unresolved |
| c1_8k_prefill | 1.0108 | 0.9892–1.0330 | 0.9942 | parity |
| c1_8k_decode | 0.9948 | 0.8825–1.1214 | 0.9073 | unresolved |
| c1_8k_wall | 0.9979 | 0.9036–1.1022 | 0.9247 | unresolved |
| c2_1k_prefill | 1.0491 | 1.0106–1.0891 | 1.0194 | faster |
| c2_1k_decode | 1.0033 | 0.8883–1.1333 | 0.9138 | unresolved |
| c2_1k_wall | 1.0054 | 0.8983–1.1254 | 0.9221 | unresolved |
| c2_8k_prefill | 1.0310 | 1.0197–1.0424 | 1.0223 | faster |
| c2_8k_decode | 0.9137 | 0.8588–0.9722 | 0.8713 | slower |
| c2_8k_wall | 0.9454 | 0.9037–0.9890 | 0.9133 | slower |
| c4_1k_prefill | 1.0321 | 1.0167–1.0478 | 1.0202 | faster |
| c4_1k_decode | 0.9275 | 0.8518–1.0099 | 0.8688 | unresolved |
| c4_1k_wall | 0.9371 | 0.8679–1.0118 | 0.8835 | unresolved |
| c4_8k_prefill | 1.0270 | 1.0131–1.0411 | 1.0163 | faster |
| c4_8k_decode | 0.9668 | 0.8534–1.0953 | 0.8785 | unresolved |
| c4_8k_wall | 0.9927 | 0.9307–1.0589 | 0.9448 | unresolved |

Round counts and acceptance use the same definitions as the first pass.

| Cell | Llmp rounds | Llmp length | SGLang rounds | SGLang gauge |
| --- | ---: | ---: | ---: | ---: |
| c1_1k | 882 | 2.896 | 940 | 2.175 |
| c1_8k | 967 | 2.642 | 1011 | 2.732 |
| c2_1k | 1401 | 3.653 | 1512 | 3.523 |
| c2_8k | 1871 | 2.734 | 1896 | 2.688 |
| c4_1k | 2843 | 3.600 | 2846 | 3.784 |
| c4_8k | 2761 | 3.707 | 2829 | 4.420 |

The two engines reported similar total rounds at C2 8K. That leaves
time per round as a priority for further profiling. The generation length
and loading protocol changed between the two B6 comparisons, so the
change in phase ratios alone cannot isolate an individual kernel's effect.

### GGUF recheck

The same job ran one Q4_K swap block with 128 decode tokens per slot.
Greedy passed on a near tie at 59/64, with zero cache violations.
Receipt `gguf-v2.json` SHA-256
`b6f8c78efd6f894a89df95aa23740fd47939b9ee2062926c9656e6ab73dfaeb0`.

| Cell | Prefill | Decode |
| --- | ---: | ---: |
| C1 1K | 1.4395 | 1.0451 |
| C1 8K | 1.3524 | 1.0048 |
| C4 1K | 1.3925 | 1.5591 |
| C4 8K | 1.3701 | 1.5419 |

### Final trace

Job `v2finalprofile` profiled the qualification binary separately on C4 1K,
C2 8K and C4 8K with 48 decode tokens. The trace shows 169 capture starts
before the measured interval and zero in it. Within the interval there were
156 cuMemMap calls and zero cuMemUnmap calls. The 131072-row fused operation
ran 1131 times in 665.4 ms across the trace. The raw database is
`spark-b:~/llmp-b6-scratch/v2-final.sqlite`, SHA-256
`8289f71c5b8499a0e3d7f24ae5ca27c852fdff3046bf65fa5a109cc769f376ea`.

## B6 third pass, 2026-12-23

The initial operator target was 235 GB/s on each of 12 cold BF16
products. After reviewing the complete cold sweep, the orchestrator
requested a third five-block comparison with the same D-142 gate.

### Review changes

Workspace growth propagates the budget flag from the node and slot
cohort. Non-capacity errors fail the batch, and a private retry releases
the shared program and its payment before allocating private backing.
Clipped peers sit out full non-causal drafts. The full-block selector is
used only if the configured slots can all fit one complete block in 64
verify rows, preserving the original adaptive schedule at larger envelopes.
The 2K Muse chunk and 4K join policy apply to at most four slots and
16K context. The 12-slot, 131K-context recipe keeps its 1K default.
The settings basis now identifies a mapping when an approval is absent.

### Cold GEMM screen

Jobs `v3cold`, `v3morebench` and `v3bench2` rotated over more than
1 GiB of weights per sample. At M64 and K6656 the two-CTA M split
achieved 111.76–113.92 GB/s, versus 214.96–226.50 for BK128 with one
CTA across M. Increasing BN to 64 or using four stages with BK128 did
not close the gap. BK256 with a 256-byte prefetch hint, three stages
through M32 and two stages thereafter gave the best overall results.
The opt-in shared memory budget selects that path, with smaller panels
for devices with less memory. The kernel keeps its dependency wait before
operand reads because the general product interface also accepts weights
produced by earlier work.

Job `v3all` screened the BK256 prototype against the B5 libraries for all
M = 2..64 at K6656 and N = 4096, 6656, 19968, 202048. Its medians were
above B5 in all 252 cases and at least 5% higher in 168 cases.
The integrated `v3real` build used the new tile at M9..64. All 224
such products exceeded B5. Its unchanged tile size at M2..8 showed
15 lower medians, so a final adjustment extends BK256 to that range.

| N | M | B5 GB/s | Integrated GB/s |
| ---: | ---: | ---: | ---: |
| 4096 | 16 | 218.70 | 233.58 |
| 4096 | 32 | 222.62 | 230.65 |
| 4096 | 64 | 210.30 | 227.28 |
| 6656 | 16 | 218.78 | 235.06 |
| 6656 | 32 | 216.85 | 232.49 |
| 6656 | 64 | 208.60 | 228.12 |
| 19968 | 16 | 226.54 | 235.33 |
| 19968 | 32 | 220.29 | 233.17 |
| 19968 | 64 | 217.76 | 229.58 |
| 202048 | 16 | 228.67 | 235.38 |
| 202048 | 32 | 216.23 | 233.25 |
| 202048 | 64 | 212.59 | 230.59 |

### Targeted serving trace and GGUF check

Job `v3real` profiled the integrated binary before extending BK256 to
M2..8. Its SHA-256 was
`2259cd9616c3beffda9a44d1a07a5d4a8425d3498af04226502aebee99b6f963`.
The retained `spark-b:~/llmp-b6-scratch/v3-final.sqlite` SHA-256 is
`acf93c500c60f06a715ceef5290aa6b9701342eb46e53ee50e51cc91edf3c1fc`.
Across the trace, compact GEMM launch count fell from 28470 to 22950
and mul_mat_f from 5864 to 2175. Uniform stream-K fixups fell from
12423 to 5713. The 87 stable top-k operations took 35.33 ms including
the merge, down from 99.59 ms. Fused logit softcapping took 24.51 ms
in 109 launches. The candidate selector walk still uses the unrolled
graph. Absolute counts include warmup and can vary with acceptance.

| Smoke cell | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| C4 1K | 1449.2 | 29.56 |
| C2 8K | 1450.5 | 16.62 |
| C4 8K | 1452.8 | 28.51 |

The same job ran one Q4_K swap block with 128 decode tokens per slot.
Greedy passed on a near tie at 59/64, with zero cache violations.
Receipt `gguf-v3.json` SHA-256
`0e86579ec51498471815a3b6d4a94603a937cb7a9458b5a7bb8ab6c37593e363`.

| Cell | Prefill | Decode |
| --- | ---: | ---: |
| C1 1K | 1.4319 | 1.0373 |
| C1 8K | 1.3532 | 0.9977 |
| C2 1K | 1.4864 | 1.5610 |
| C2 8K | 1.3571 | 1.4858 |
| C4 1K | 1.3519 | 1.5520 |
| C4 8K | 1.3570 | 1.6772 |

### Final cold check

Job `v3last` repeated three interleaved B5 and final operator sweeps on
spark-b. The final runtime SHA-256 was
`27c82b54ba1a82c93c91056ac9a22b477a61ef010b8f532280c9a9e21e101950`.
All 252 median throughput ratios exceeded one and 169 reached 1.05×.
The smallest improvement was 1.0012×. These are point estimates.
Only one required product reached 235 GB/s. The operator target remains
unmet. The serving comparison below measures the effect on both phases.

| N | M16 B5 | M16 B6 | M32 B5 | M32 B6 | M64 B5 | M64 B6 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | 217.80 | 233.05 | 221.49 | 230.78 | 208.88 | 227.19 |
| 6656 | 218.91 | 234.72 | 216.10 | 232.07 | 208.55 | 228.24 |
| 19968 | 227.42 | 234.86 | 221.44 | 232.70 | 220.30 | 229.06 |
| 202048 | 228.61 | 235.37 | 216.48 | 233.31 | 212.98 | 230.42 |

The isolated C1 8K GGUF repeat in `v3last` returned 1.3593× prefill
and 1.0444× decode. Greedy passed on a near tie at 24/64 with zero
cache violations. Receipt `gguf-repeat.json` SHA-256
`5cfc00c5e713394bc5d3a87bda5389eb862165fd7a21199711638b0155725f5b`.
The two C1 8K point estimates straddle one. This check cannot establish
a statistically significant gain.

### Checks on spark-b

- `v3cpu` passed 15 policy, 180 runner, 78 spec, 46 schedule, 118
  decoding, 49 settings and 239 planner tests. `v3suites` repeated the
  239 planner tests and passed 111 lowering tests with the new patterns.
  `v3lastbuild` repeated the 180 runner tests with the single-program
  construction allowance assertion.
- `v3lastgpu` passed 11 focused GPU tests and repeated six under both
  memcheck and racecheck, with zero errors and zero hazards. The first
  softcap implementation failed against double precision under fast math.
  The replacement evaluates tanh through a bounded exponential and passed
  the original tolerance. The rotation test now checks 13 rows.
- `v3quality` checked the final BF16 binary against SGLang with
  `runai_streamer`. Greedy matched 64/64 at 1K and passed on a near
  tie at 60/64 at 8K, with zero cache violations. Two clean four-slot
  launches preserved all 24 focal tokens when all three peers changed.

### Final five-block swap ABBA

**NOT_QUALIFIED**. Four required cells were faster, two reached parity
and six remained unresolved. None were slower by the gate. Both B5
gap cells cleared the gate, with C4 1K prefill at 1.0343× and C4 8K
decode at 1.0327×. The lowest one-sided bound was 0.9280× for C1 1K
prefill. All six unresolved bounds fell below 0.9900×. Wall results
are diagnostic. Both BF16 approvals remain unchanged.

Job `v3abba` on spark-b used the final runtime above, four slots, 16K
context and 256 decode tokens against `llmp-sglang-reference:20261207`
with DFLASH and `--load-format runai_streamer`. Greedy matched 64/64
and `cache_n_violations` was zero. The independent invocation of
`python3 tools/parity_gate.py --equiv-bound 0.01 bf16-v3.json` exited 1.

| Cell | Ratio | 95% CI | One-sided 95% lower bound | Status |
| --- | ---: | ---: | ---: | --- |
| c1_1k_prefill | 1.0317 | 0.8988–1.1843 | 0.9280 | unresolved |
| c1_1k_decode | 1.1392 | 1.0111–1.2836 | 1.0395 | faster |
| c1_1k_wall | 1.1354 | 1.0093–1.2774 | 1.0373 | faster |
| c1_8k_prefill | 0.9989 | 0.9843–1.0136 | 0.9877 | unresolved |
| c1_8k_decode | 1.0582 | 0.9417–1.1892 | 0.9675 | unresolved |
| c1_8k_wall | 1.0480 | 0.9525–1.1531 | 0.9739 | unresolved |
| c2_1k_prefill | 1.0423 | 0.9966–1.0901 | 1.0070 | parity |
| c2_1k_decode | 1.0580 | 0.9571–1.1695 | 0.9796 | unresolved |
| c2_1k_wall | 1.0569 | 0.9634–1.1595 | 0.9844 | unresolved |
| c2_8k_prefill | 1.0221 | 1.0115–1.0328 | 1.0140 | faster |
| c2_8k_decode | 1.0095 | 0.9235–1.1034 | 0.9428 | unresolved |
| c2_8k_wall | 1.0114 | 0.9490–1.0779 | 0.9631 | unresolved |
| c4_1k_prefill | 1.0343 | 1.0192–1.0496 | 1.0227 | faster |
| c4_1k_decode | 1.0162 | 0.9438–1.0943 | 0.9601 | unresolved |
| c4_1k_wall | 1.0181 | 0.9524–1.0883 | 0.9673 | unresolved |
| c4_8k_prefill | 1.0139 | 1.0120–1.0158 | 1.0124 | faster |
| c4_8k_decode | 1.0327 | 0.9868–1.0808 | 0.9972 | parity |
| c4_8k_wall | 1.0241 | 0.9992–1.0495 | 1.0049 | parity |

Rounds sum ten timed batches per engine per cell from the job log.
Llmp length is one plus total accepted tokens divided by total drafts.
SGLang rounds use the change in `sglang:spec_verify_calls_total`.
Its length column averages the ten post-batch `sglang:spec_accept_length`
gauges, which can include history from earlier batches.

| Cell | Llmp rounds | Llmp length | SGLang rounds | SGLang gauge |
| --- | ---: | ---: | ---: | ---: |
| c1_1k | 817 | 3.127 | 940 | 2.175 |
| c1_8k | 940 | 2.716 | 1011 | 2.732 |
| c2_1k | 1449 | 3.531 | 1512 | 3.523 |
| c2_8k | 1886 | 2.713 | 1896 | 2.688 |
| c4_1k | 2824 | 3.625 | 2846 | 3.784 |
| c4_8k | 2812 | 3.640 | 2829 | 4.420 |

SHA-256 receipts in `spark-b:~/llmp-b6-scratch/`

- `bf16-v3.json` — `588a364dd7afcf06702a1fa4ada1271c08994afa79f6dd8f9ccbfce6fc9b6808`
- `abba.py` — `307a603f6bfa97c286ec457920b3a99c29266b8f12e07a93f7b89b08496bbf61`
- `gate-v3.sh` — `ff5cd03cee7800edabdc48923395a35b1702dfdd37f4558b90eab3fb742b1c1b`

## B6 fourth pass

Review found a C1 Q4_K regression against B5 that the llama.cpp
comparison could miss. The two-bucket anchor policy now requires
half-precision target matrices. Quantized targets, including Q4_K
and Q4_0, keep the adaptive widths and plain calibration. The original
anchor calibration tests run alongside the half-precision cases.
The unmeasured cuBLASLt heuristic expansion was reverted.

The multi-row D128 group-one refusal now applies only to 16 rows and
four query heads per KV head. The grouped path also runs a nine-row
partial tile against the reference. Fused softcap uses tanh near zero
to avoid cancellation at reciprocal scales of 1e-9 and 1e9.

The v3 quality check matched 64/64 greedy tokens at 1K and 60/64 at
8K, where the first difference passed the near-tie check.

### Direct Q4_K regression check

Jobs `v4time` and `v4reverse` compared B5 and v4 on spark-b with one
live request, 16K context, 256 decode tokens and two resident runtimes.
The first three ABBA blocks per slot configuration ran v4 on the outside.
Four-slot 1K measured 0.9899× (slower), so a further three blocks reversed
the order and used new prompt salts starting at 1600. They measured
1.0132× at 1K. At 8K the two sets measured 1.0512× and 1.3710×.
The combined rows below retain every block, with both orders expressed
as v4 over B5. Rates are geometric means in tokens per second.

| Slots | Prompt | Blocks | B5 | v4 | Ratio | 95% CI |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1K | 3 | 28.243 | 28.259 | 1.0006 | 0.9432–1.0614 |
| 1 | 8K | 3 | 53.977 | 54.102 | 1.0023 | 0.5450–1.8434 |
| 4 | 1K | 6 | 29.136 | 29.179 | 1.0015 | 0.9860–1.0172 |
| 4 | 8K | 6 | 41.956 | 50.369 | 1.2005 | 0.9271–1.5546 |

The earlier 14–20% loss did not reproduce in the aggregate estimates.
All four comparisons remain unresolved. Acceptance varied widely at 8K.
For example, the one-slot B5 arms ranged from 28.41 to 118.38 tokens/s.
The extra blocks changed both order and prompts, so the difference
cannot be attributed to order alone.

### BF16 sanity check

Job `v4time` repeated the first swap ABBA block of the five-block v3 run
with the same prompts, SGLang image, streamer and 256 decode tokens.
The v4/v3 column compares the geometric mean of the two llmp arms across
runs. All six were within 0.52% of v3. The fresh SGLang comparison has
three point estimates below one. One block leaves all cells unresolved.

| Decode | SGLang tok/s | v4 tok/s | v4/SGLang | v4/v3 |
| --- | ---: | ---: | ---: | ---: |
| C1 1K | 10.276 | 13.663 | 1.3296 | 0.9973 |
| C1 8K | 10.204 | 9.454 | 0.9266 | 1.0052 |
| C2 1K | 19.426 | 21.036 | 1.0829 | 1.0037 |
| C2 8K | 17.352 | 16.973 | 0.9782 | 0.9950 |
| C4 1K | 41.474 | 39.011 | 0.9406 | 0.9999 |
| C4 8K | 34.385 | 36.613 | 1.0648 | 0.9980 |

All four v4 receipts matched 64/64 greedy tokens and recorded zero
cache violations. In `v4q1.json`, one-slot 1K Q4_K prefill measured
`0.9936×` vs B5 (CI `0.9905–0.9967×`, `slower` vs B5; still `1.35–1.49×`
vs `llama.cpp` in the v3 GGUF check), while the table above reports decode
throughput. No approval changed. Job `v4cpu` passed 486 tests
(policy 15, runner 180, spec 78, draft schedule 46, decoding 118,
settings 49). Job `v4ext` passed both owner capability tests and all
202 enabled extended GPU tests, including those two. Three benchmarks
were disabled. Qwen Q4_0 retains the adaptive selector by construction
and was not timed.

SHA-256 receipts on spark-b under `~/llmp-b6-scratch/` unless specified

- B5 `~/llmp-b5-scratch/llmp-runtime-b5-rev` — `c20a86f179fd93f03d6e0d118b1d9777f547d82085d5192fa1624c569755bec6`
- v4 `~/llmp-b6/build/spark-121/src/runtime/llmp-runtime` — `0f5bbc779915aba2d2e863629d7fa8a33ddbcab9ba7ad10a2f5db745a4639b00`
- `v4.py` — `a27fd3d1e6940f2965e342681ae02470e3010179b4848f2553fac2055ce6bd4e`
- `v4q1.json` — `e9c291b178041772fb3e7f37dc49a3b595d4ec4aff0233f778cc48c3c54406e2`
- `v4q4.json` — `7290489766a395a3e91f58f5760dc389ff415bee773d0fc3e96ea9a3407207c9`
- `v4reverse.json` — `fdc97d285e159b7df38c0d664f68d1cdd439c5aa2b124da578aa9c10168c1058`
- `v4bf.json` — `ad053965b1ed586935444a98353302c5443f4bf6314365678e94e5e84de104a8`

## Review file list

- `docs/experiments/prem4-muse15-b6/README.md`
- `src/engine/batch_resources.cc`
- `src/engine/decoding.cc`
- `src/engine/decoding.h`
- `src/engine/model_runner.cc`
- `src/engine/model_runner.h`
- `src/execution/draft_schedule.cc`
- `src/execution/draft_schedule.h`
- `src/kernels/ggml/fattn_owner_common.cu`
- `src/kernels/ggml/fattn_owner_common.h`
- `src/kernels/ggml/llmp_fused.cu`
- `src/kernels/ggml/llmp_ops.cc`
- `src/kernels/ggml/llmp_ops.cu`
- `src/kernels/ggml/llmp_ops.h`
- `src/kernels/ggml/lower.cc`
- `src/kernels/ggml/mqa_sparse.cu`
- `src/kernels/ggml/ops.cu`
- `src/kernels/ggml/recipe_entries.inc`
- `src/kernels/ggml/validate_ext.cc`
- `src/planner/pattern.cc`
- `src/planner/pattern.h`
- `src/planner/select.h`
- `src/runtime/component_build.cc`
- `src/runtime/component_domain.cc`
- `src/runtime/llm_execution.cc`
- `src/runtime/model_settings.cc`
- `src/spec/mappings/frontier.cc`
- `tests/unit/decoding_test.cc`
- `tests/unit/draft_schedule_test.cc`
- `tests/unit/ggml_ext_ops_test.cc`
- `tests/unit/llm_policy_test.cc`
- `tests/unit/model_runner_test.cc`
- `tests/unit/model_settings_test.cc`
- `tests/unit/spec_test.cc`
