<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Two-Spark roofline diagnostics through Wave 7G

Wave 7C exercises `4e43a4226` (W7B-1 and W7B-2) plus the merged KV-B
fix below. M4 remains open. The traces show which work disappeared and
where time remains, but cannot establish hardware saturation.

## What blocked default MLA

At the base revision both NVFP4 ranks refused 8K planning with
`partition weight exceeds bound resource`. Expanded prompt groups can
read beyond a rank's half of merged KV-B. The planner could promote the
leaf to a whole weight, but activation had already selected half. The fix
charges and binds the full merged matrix for latent-cache MLA on each
rank, using a rank-local view for head-split consumers. A 512 × 32,768
two-byte matrix therefore costs an extra 16 MiB per rank per such layer.
In a banded cell, a whole `kv_b` makes `CellClosure` require both band
files for that layer on each rank.

**Open limitation.** Separate `k_b` and `v_b` retain their existing splits.
Grouped expansion transposes and packs K but can read dense V directly
through a reshape. A group that needs the whole V backing can therefore
still exceed the rank's binding. The same role also covers quantized V,
which is decoded before grouping. Applying the merged policy to that
role unconditionally would also replicate quantized weights.

Simply replicating the computation doubled the traffic in the small
reference test. Slicing the backing also needs the rank offset in nested
views and packed strides for the outer-axis slice. The reference test
caught incorrect rank-1 output and live EXL3 rejected stale outer strides.
The regression case checks the whole leaf, local packed view, collective
counts and results against the unsplit graph. Forced partial groups add
one query all-gather per rank to the output all-reduce. The placement
model counts only the reduction, so the test accounts for the gather
separately. The resource
bound remains enforced. Both GLM formats completed simultaneous 8K C4
at chunk 1,024 on the corrected build.

## Protocol

On 2026-12-24, two GB10s ran the development pair with dual-rail RDMA,
`spark-local`, TP2, context 9,216, four slots and 1,024-row chunks.
DSpark used one slot, 256 rows, shared memory mode and a 64 MiB client
pool as in Wave 7A. The existing flexible store supplied GLM-5.3 EXL3
4 bpw (`209ab5498e6c`), DFlash2 (`6bcdc19a025f`), GLM-5.3 NVFP4
(`6be97b22204c`), DeepSeek-V4.1 EXL3 2.9 bpw (`1b5de67db2bc`) and
DSpark (`cc02d2fe61af`). No imports or diagnostic MLA override.

The loopback streaming chat client used greedy generation and
`enable_thinking=false`. After a short warmup, the plain arms took an 8K
request, then all arms except DSpark primed C1/C2/C4 with up to 64 tokens
each and repeated those widths for measurement. The plain arms ended with
four simultaneous 8K requests. DSpark used a four-token warmup and one
128-token reply. All rates are aggregate tokens/s. Prefill counts prompt
tokens from earliest request to latest first visible delta, including HTTP
and any intervening decode. Decode counts completion tokens minus one per
request from earliest first to latest last visible delta.

Wave 7A (`96600530c`) only supplies traced rates. Its GLM EXL3 used 256
rows, NVFP4 forced absorbed MLA and DeepSeek staggered C4 prefill starts
by 350 ms. Compare traced rows across waves with those differences in mind.
Clean rows measure Waves 7C, 7E and 7G without profiler overhead. Each throughput
cell reports one observation from the final pass of its wave. Earlier
attempts are reported separately below. There is no independent quality
comparison, repeated interleaved ABBA, confidence interval or D-142
qualification here.

## Throughput

| Model | Run | 8K C1 | 8K C4 | Decode C1 | C2 | C4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GLM EXL3 | 7A traced | 652.14 | 1146.96 | 29.66 | 49.84 | 74.39 |
| GLM EXL3 | 7C traced | 1390.09 | 1737.56 | 32.24 | 52.69 | 83.65 |
| GLM EXL3 | 7C clean | 1392.70 | 1745.53 | 33.94 | 53.17 | 85.27 |
| GLM EXL3 | 7E traced | 1452.29 | 1738.07 | 31.13 | 51.49 | 78.60 |
| GLM EXL3 | 7E clean | 1451.89 | 1754.99 | 33.56 | 51.43 | 75.21 |
| GLM EXL3 | 7G traced | 1754.58 | 1944.28 | 32.35 | 49.80 | 80.17 |
| GLM EXL3 | 7G clean | 1770.24 | 1948.90 | 33.74 | 51.08 | 83.82 |
| GLM DFlash2 | 7A traced | — | — | 29.67 | 40.56 | 67.19 |
| GLM DFlash2 | 7C traced | — | — | 41.85 | 47.42 | 75.91 |
| GLM DFlash2 | 7C clean | — | — | 48.14 | 48.71 | 89.15 |
| GLM DFlash2 | 7E traced | — | — | 52.50 | 53.20 | 93.12 |
| GLM DFlash2 | 7E clean | — | — | 42.48 | 57.79 | 85.57 |
| GLM DFlash2 | 7G traced | — | — | 56.15 | 67.25 | 121.81 |
| GLM DFlash2 | 7G clean | — | — | 57.00 | 65.66 | 94.34 |
| GLM NVFP4 | 7A traced | 579.61 | 845.75 | 16.24 | 27.07 | 41.92 |
| GLM NVFP4 | 7C traced | 813.26 | 977.36 | 17.08 | 28.52 | 43.18 |
| GLM NVFP4 | 7C clean | 809.28 | 977.03 | 18.02 | 30.18 | 47.27 |
| GLM NVFP4 | 7E traced | 1124.02 | 1312.40 | 18.38 | 32.11 | 50.14 |
| GLM NVFP4 | 7E clean | 1123.13 | 1312.39 | 18.93 | 32.89 | 49.31 |
| GLM NVFP4 | 7G traced | 1226.39 | 1476.80 | 18.38 | 32.73 | 52.91 |
| GLM NVFP4 | 7G clean | 1227.65 | 1475.33 | 19.06 | 33.74 | 55.08 |
| DeepSeek EXL3 | 7A traced | 440.66 | 549.82 | 23.13 | 35.21 | 50.10 |
| DeepSeek EXL3 | 7C traced | 953.93 | 1159.17 | 27.66 | 43.27 | 71.67 |
| DeepSeek EXL3 | 7C clean | 963.94 | 1179.04 | 31.47 | 52.68 | 80.05 |
| DeepSeek EXL3 | 7E traced | 915.30 | 1136.03 | 28.87 | 45.59 | 74.12 |
| DeepSeek EXL3 | 7E clean | 915.87 | 1136.48 | 30.16 | 50.35 | 80.97 |
| DeepSeek EXL3 | 7G traced | 1209.66 | 1323.31 | 28.88 | 47.25 | 80.32 |
| DeepSeek EXL3 | 7G clean | 1050.73 | 837.26 | 32.55 | 51.32 | 81.35 |
| DeepSeek DSpark | 7A traced | — | — | 39.15 | — | — |
| DeepSeek DSpark | 7C traced | — | — | 42.31 | — | — |
| DeepSeek DSpark | 7C clean | — | — | 55.36 | — | — |
| DeepSeek DSpark | 7E traced | — | — | 68.46 | — | — |
| DeepSeek DSpark | 7E clean | — | — | 70.94 | — | — |
| DeepSeek DSpark | 7G traced | — | — | 54.77 | — | — |
| DeepSeek DSpark | 7G clean | — | — | 54.71 | — | — |

Across the initial, partition-only and final 7E clean runs, GLM EXL3 C4
decode measured 84.26 / 79.29 / 75.21 tok/s, all below 7C's 85.27.
DFlash2 speedups over plain GLM in the same attempt ranged from
1.25–1.75× at C1, 1.01–1.12× at C2 and 1.03–1.14× at C4.
DSpark C1 measured 66.69 tok/s in an earlier clean run and 70.94 in
the final pass. The attempts span different builds, so the differences
cannot be attributed to any one change.

From 7A to 7C, traced 8K C1/C4 rose 2.13×/1.51× for GLM EXL3, 1.40×/1.16× for
NVFP4 and 2.16×/2.11× for DeepSeek. Each wave uses its final build for every arm. Earlier clean observations on the base
show substantial variation. DeepSeek C4 was 776.77 prefill and 44.82
decode, while C1 was 962.47 and 31.49. DSpark was 62.15. The MLA fix
doesn't explain changes on DeepSeek. These are reasons to repeat the
measurements before drawing policy conclusions.

## Traced time by rank

Each pair reads rank 0 / rank 1. Both runtimes used Nsight Systems with
`--sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node`.
The analysis aligns client UTC timestamps with the SQLite session start
and interpolates rank 1's clock offset from minimum-RTT exchanges at both
ends. Busy counts the union of kernel intervals clipped to the client
window. Gap is total remaining wall time, including copies, host work and
synchronization. Collective share divides summed RDMA `Process` kernel
time (including waits) by summed kernel time. Overlaps count in both
sums. Busy includes waiting kernels and cannot establish SM utilization.

| Model | Phase | 7A busy % | 7C busy % | 7E busy % | 7A gap ms | 7C gap ms | 7E gap ms | 7A collective % | 7C collective % | 7E collective % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GLM EXL3 | 8K C1 | 55.4/55.1 | 86.92/87.11 | 90.67/90.85 | 5602.74/5640.37 | 770.94/759.6 | 526.01/515.96 | 11.74/10.77 | 13.52/14.07 | 13.54/14.13 |
| GLM EXL3 | 8K C4 | 74.91/74.17 | 92.61/92.07 | 92.79/92.3 | 7169.17/7379.83 | 1393.59/1494.91 | 1358.74/1452.43 | 14.06/13.1 | 14.34/14.39 | 14.41/14.42 |
| GLM EXL3 | Decode C1 | 89.94/84.97 | 90.81/92.96 | 88.76/89.84 | 213.69/319.15 | 179.62/137.56 | 227.56/205.65 | 10.01/5.35 | 4.06/7.24 | 5.48/7.17 |
| GLM EXL3 | Decode C2 | 90.31/86.79 | 91.81/92.66 | 89.69/90.29 | 244.96/333.91 | 195.76/175.61 | 252.26/237.53 | 10.79/7.41 | 5.39/6.42 | 5.79/6.75 |
| GLM EXL3 | Decode C4 | 87.43/87.31 | 90.43/92.19 | 88.42/90.1 | 425.82/429.86 | 288.25/235.27 | 371.19/317.44 | 8.67/8.08 | 5.87/7.8 | 6.16/7.93 |
| GLM DFlash2 | Decode C1 | 63.88/62.33 | 79.47/78.22 | 88.93/87.13 | 766.85/799.89 | 309.02/327.82 | 132.88/154.46 | 16.36/16.03 | 5.11/6.29 | 5.34/5.72 |
| GLM DFlash2 | Decode C2 | 88.04/78.79 | 86.84/83.22 | 87.66/85.55 | 371.46/658.96 | 349.66/445.96 | 292.22/342.36 | 13.78/8.18 | 5.77/7.04 | 5.56/5.78 |
| GLM DFlash2 | Decode C4 | 76.71/75.54 | 86.31/83.21 | 83.42/82.29 | 873.57/917.61 | 454.6/557.48 | 448.74/479.35 | 23.45/23.58 | 6.76/7.53 | 4.93/5.62 |
| GLM NVFP4 | 8K C1 | 57.03/56.93 | 82.26/82.4 | 92.43/92.65 | 6072.94/6087.29 | 1787.43/1772.46 | 551.91/535.51 | 9.29/8.64 | 9.13/9.15 | 10.45/10.72 |
| GLM NVFP4 | 8K C4 | 73.12/72.69 | 86.76/86.43 | 92.73/92.26 | 10413.48/10581.47 | 4438.15/4550.7 | 1814.34/1932.57 | 9.07/8.45 | 9.0/9.02 | 11.35/11.09 |
| GLM NVFP4 | Decode C1 | 89.92/86.12 | 90.9/90.9 | 93.61/94.05 | 390.82/538.33 | 335.8/335.49 | 219.01/203.93 | 7.46/3.05 | 3.43/3.9 | 2.81/3.81 |
| GLM NVFP4 | Decode C2 | 88.89/85.55 | 88.41/88.68 | 94.19/94.41 | 516.83/672.37 | 512.11/500.06 | 227.99/219.38 | 8.12/4.6 | 3.5/4.43 | 3.35/4.09 |
| GLM NVFP4 | Decode C4 | 84.75/83.41 | 83.59/85.75 | 93.15/94.26 | 916.93/997.39 | 957.72/831.94 | 344.27/288.52 | 8.05/6.88 | 4.03/7.01 | 3.48/4.94 |
| DeepSeek EXL3 | 8K C1 | 70.35/70.29 | 83.14/83.25 | 80.17/80.23 | 5511.12/5523.33 | 1447.78/1438.24 | 1774.69/1769.08 | 17.83/17.99 | 12.92/12.12 | 11.17/11.52 |
| DeepSeek EXL3 | 8K C4 | 87.1/87.16 | 94.98/94.67 | 94.52/94.22 | 7687.62/7655.26 | 1418.21/1507.66 | 1580.88/1668.02 | 17.01/19.01 | 12.4/12.5 | 11.08/11.26 |
| DeepSeek EXL3 | Decode C1 | 85.9/82.13 | 88.6/89.09 | 85.18/87.31 | 384.09/486.5 | 259.54/248.39 | 323.35/276.87 | 16.1/12.82 | 6.85/8.26 | 5.62/9.05 |
| DeepSeek EXL3 | Decode C2 | 86.24/83.58 | 87.82/89.33 | 85.3/86.49 | 492.29/587.38 | 354.58/310.74 | 406.24/373.37 | 15.12/19.26 | 8.02/10.33 | 5.99/8.34 |
| DeepSeek EXL3 | Decode C4 | 78.51/79.48 | 88.46/89.36 | 86.39/87.27 | 1080.87/1031.92 | 405.86/373.97 | 462.85/432.94 | 12.49/26.4 | 8.68/10.16 | 7.15/8.92 |
| DeepSeek DSpark | Decode C1 | 64.82/62.21 | 62.75/63.13 | 83.06/81.12 | 1141.19/1225.73 | 1118.07/1106.54 | 314.34/350.31 | 18.34/11.48 | 7.55/15.74 | 6.86/7.7 |

`/tmp/llmp-w7c-profiles/` is temporary workstation scratch. Each arm
has both rank logs and SQLite exports, both configurations and the full
client SSE log. Clean logs are in `clean/`, earlier runs in `attempts/`.
All ten final databases passed SQLite quick checks with kernel activity
in all 38 rank windows. The harness terminated each server after the last
request. Reported rates use complete client windows, excluding shutdown.

## Where time went in 7C

- **DeepSeek communication.** In each rank's 63-step decode window,
  7A launched 10,269 stage and 10,269 consume kernels at every width.
  In 7C, C1 had 5,166 single-kernel calls and 126 stage/consume launches.
  C2 and C4 each had 5,040 and 378. Counting a pair as one gives 163 → 83
  per step, with 326 → 84/86/86 actual launches. This counts chunk pairs,
  not network packets. Rank-0 C1 collective share fell from 16.10% to
  6.85%. The hybrid implementation uses a single block for calls up to
  128 KiB. Larger calls still use stage and consume launches.
- **DeepSeek execution.** Rank-0 8K C1 shows 64 four-row, 32-head
  `LidScoreKernel` launches (27.70 ms) and decode C1 shows 504 one-row
  launches. The old five-pass index path's 64 SIMT 128×32 GEMMs
  (345.27 ms) and 64 ReLUs (300.96 ms) disappeared. Other SIMT products
  remain. The 2,464-launch EXL3 GEMM specialization (3,060.51 ms) is
  absent and 312 batched Hadamard reconstructions take 58.84 ms,
  consistent with batched `wo_a`. That timing excludes the following
  product. C1 prefill gaps fell from 5.51 to 1.45 s. The traces cannot
  separate lookahead from parallel lowering or assign the speedup to
  any one change.
- **GLM.** Grouped NVFP4 expansion ran on both ranks. At C1, rank 0
  launched 110 dimension-256 FA2 forward kernels and rank 1 launched 33.
  Rank 0 launched 440 at C4. Latent attention also ran, consistent with
  mixed expanded and absorbed segments. The grouped pipe ran 656 times at
  each width, BM=64 with three stages at C1 (35.67% of kernel time)
  and BM=128 with two at C4 (25.66%). The leading BF16 warp product alone
  took 43.06% of C1 decode. NVFP4 C4 rank-0 decode gaps grew by 41 ms.
  GLM EXL3 C1 prefill spent 22.34% in prompt gate/up and 13.08% in
  down products. C1 decode spent 27.05% in the leading EXL3 GEMV,
  20.10% in the first cooperative MoE kernel and 12.63% in L2 prefetch.
- **Speculation.** Clean DFlash2/plain ratios were 1.42×, 0.92× and
  1.046×. C4 previously gave 69.70 against 86.57 clean and the final
  trace gave 75.91 against 83.65. Neither C2 nor C4 warrants enabling
  from this evidence. DFlash2's longest rank-0 kernel-free intervals
  went from 394/51/95 to 29/56/97 ms. The long C1 pause disappeared
  in this sample. The trace shows KDA commit work but does not isolate
  sharded saves from pre-planning. DSpark clean was 1.76× plain C1
  on a different prompt and reply length. Its longest traced gap fell
  from 511 to 343 ms, still substantial. Maximum inter-delta delay was
  444 ms traced and 100 ms clean. An earlier 7C trace had only a 26 ms
  maximum kernel gap. Pre-planning has not demonstrably removed stalls.

## Remaining headroom after 7C

Using the [Wave 5E](m4-wave5e-roofline-media.md) first-band useful weight bytes
per rank (dense plus active experts) times clean C1 tokens/s gives about
180 GB/s GLM EXL3, 192 GB/s NVFP4 and 154 GB/s DeepSeek, respectively
77%, 82% and 66% of the 235 GB/s reference. For GLM EXL3 C4 the simple
bandwidth model gives about 101–103% of the reference. Values above
100% illustrate the limits of estimating traffic from useful bytes.
No DRAM or FLOP counters were collected. DeepSeek C1 decode still spends
35.60% of rank-0 kernel time in the leading EXL3 GEMV. Its C1 prefill
post-normalization and 512-wide attention take 10.66% and 10.03%.
Priorities include the speculative stalls, C4 variability, NVFP4 grouped
products and measuring memory traffic and EXL3 shape-4 spills directly.
The 7A register probe alone cannot establish dynamic spill traffic.

## Wave 7E verification

The first run of `b47cb7b1c` refused both DeepSeek arms on both ranks
during startup planning. The shifted four-stream HC component emits
`kSinkhornHcInit` with a sixth input for the previous mix before the
partitioner runs. The partitioner rejected it as a later planner fusion.
It now accepts that shifted form under the existing whole-tensor rule.
A two-rank test checks the previous mix and all four output shapes on
each rank. The five-input planner form remains outside the exception.

After the partition fix, DSpark accepted the seven-token warmup but
both ranks refused the 19-token prompt with `the plan report inventory
could not be funded`. Starting with a short prompt of comparable size
also failed. The [shifted Sinkhorn crossover](w7d2-kernels.md#shifted-sinkhorn-crossover)
makes 256 rows a poor guide to short-prefill planning costs. At 32 rows
the corridor decomposes into more operations. Startup now measures that
boundary in both supported head modes for shifted HC chunks of 33–288
rows. Joined probes divide 32 rows evenly among owners, rounding down.
Outside that range the full chunk already decomposes. In the measured
DSpark run the setup inventory grew from 16 to 18 shapes
and the maximum primitive fallback count from 80 to 120. The unchanged
warmup and 128-token measurement then completed clean and traced. This
changes the measured resource envelope without relaxing the memory limit.

Both Sparks prepared the locked ExLlamaV3 sources with patch 0041.
The corrected build repeats the protocol above, running GLM EXL3 plain,
DFlash2, NVFP4, DeepSeek plain and DSpark in that order, clean first
and then traced, in one exclusive job per host. Each arm starts fresh.
The workstation directory `/tmp/llmp-w7e-profiles/` holds the traced
runs and `summary.md`, with clean logs in `clean/`, earlier GLM runs in
`attempts/clean/` and `attempts/partition/clean/`, the earlier DSpark run
in `pclean/` and a separate NVFP4 startup with `--debug-plans` in `diag/`.
M4 remains in progress. The diagnostic runs provide no
independent quality check or D-142 qualification.

All ten final SQLite databases passed `PRAGMA quick_check`. All 38
rank windows contained kernels. The [throughput](#throughput) and
[rank tables](#traced-time-by-rank) use actual SSE usage. One clean
plain GLM EXL3 C4 request stopped at 60 tokens. All other non-DSpark
decode measurements reached 64 per request. DSpark generated 128.

### Prefill pauses

The following sums measure kernel-free intervals in milliseconds at
repeated chunk transitions, rank 0 / rank 1. They exclude the initial
wait and the tail after the final kernel. GLM EXL3 uses row stores to
BF16 embedding gathers, NVFP4 uses KDA chunk to batched BF16 conversion,
and DeepSeek uses row or grouped stores to paging gathers. The GLM
windows contain eight long transitions including the short final chunk,
DeepSeek seven. These are trace markers for chunk boundaries. Neither
the trace nor the client separates worker lookahead from changes in
planning, lowering or communication.

| Plain arm | C1 7C | C1 7E | C4 7C | C4 7E |
| --- | ---: | ---: | ---: | ---: |
| GLM EXL3 | 404/397 | 166/158 | 869/951 | 650/732 |
| GLM NVFP4 | 1321/1309 | 201/187 | 3403/3486 | 842/938 |
| DeepSeek EXL3 | 1015/1003 | 1346/1343 | 666/729 | 850/916 |

NVFP4 clean prefill rose 39% at C1 and 34% at C4. DeepSeek clean
prefill fell 5% and 4%. Its longest rank-0 boundary pause grew from
164 to 597 ms at C1 and from 213 to 399 ms at C4.

### Kernel and speculative execution checks

- **GLM NVFP4.** Both ranks still reported 79 missing qualifications
  in both passes. The first 1,024-row debug plan on each rank listed
  79 missing `bf16_product_input_and_result` changes. The [Sinkhorn
  storage extension](w7d2-sinkhorn-storage.md) covers residual carry.
  `CorridorPrefillVec4Kernel` went from zero to 704 launches per rank
  at each prefill width. All 656 grouped pipe launches per rank at
  each width retained plain epilogue 0 and F32 input/output. There was
  no grouped BF16 SwiGLU launch despite the [operator result](w7d2-kernels.md).
- **NVFP4 C4 decode.** Distinct nonzero CUDA kernel graph node IDs fell
  from 5,237/5,236 to 1,867/1,866. Each rank ran 2,142
  `GdnOwnersConvKernel` calls and zero `KdaStepKernel` calls, previously
  zero and 8,568. This is consistent with `GdnOwnersMatch`. Gaps fell
  from 958/832 to 344/289 ms. The graph totals include other changes.
- **GLM EXL3.** C1 decode went from 9,052 `L2PrefetchKernel` launches
  per rank to zero on unified memory. Clean C1 fell from 33.94 to
  33.56 tok/s. The removed kernel time did not translate into a measured
  throughput gain in this run.
- **DeepSeek.** Rank 0 ran seven 1,024-thread, 20-column
  `HcPostNormRowsKernel` launches in each 8K window with 64 registers
  per thread and zero local bytes. In C1 decode the five-bit EXL3 GEMV
  grid of 96 blocks (10,080 launches) gave way to 192 blocks (2,520),
  consistent with four `wo_a` heads per call across 40 layers and 63
  steps. Total GEMV launches fell from 25,767 to 18,207. There is no
  net `Copy4d` launch reduction to claim. Rank 0 had 626 calls in C1
  prefill and 5,040 in C4 decode in both waves. Half of each 7E count
  now converts to F16 during the copy. C1 decode had zero in both.
- **DSpark.** The follower's `PrepareVote` keeps `decode_open_` across
  verify, draft, commit and recognized state verbs. The trace does
  not expose the flag itself. Maximum gaps fell from 343/337 to
  31/29 ms and total gaps from 1,118/1,107 to 314/350 ms. Clean
  accepted 101 of 111 drafted tokens as in 7C. Traced accepted 104
  of 117, so different speculative work also affects the comparison.
- **DFlash2.** Clean C1/C2/C4 ran at 1.27×/1.12×/1.14× plain.
  Across the server lifetime, speculative/plain wave counts at those
  widths were 41/0, 34/2 and 29/2 clean, 43/1, 32/2 and 35/2 traced.
  The 7C C4 mix was 29/2 clean and 20/59 traced. Both final 7E passes
  favored speculation, but the earlier partition-only run still gave
  22/52 clean at C4. Repeat before changing policy.

## Wave 7G verification

Both Sparks built `471ecefca` with `spark-local`, RelWithDebInfo and
ExLlamaV3 patch 0041. The same flexible store supplied all five arms.
One exclusive job per host ran the five clean arms followed by the five
node traces in 7E order. A second paired job repeated all three GLM arms
clean then traced to remove short replies. The tables use that GLM repeat
and the original DeepSeek pair. Selection was by completion length.

Chat Completions keeps EOS enabled. Only literal Completions supports
`ignore_eos`. The initial GLM short prompt asked for comma-separated
integers. Plain EXL3 stopped at 24 tokens for one clean C2 request,
38 for one clean C4 request and 44 for traced C1. For the repeat,
all three GLM arms used “List the integers from 1 through N with their
squares, one equation per line. Start immediately and do not stop.”
N was 500 + 10 × concurrency + zero-based request index, plus 100 for
priming. Warmup, 8K and DeepSeek prompts were unchanged from 7E.
The new short prompts can change routing and draft acceptance.

All measured decode requests reached 64 tokens each or 128 for DSpark.
All plain prefill requests used 8,192 prompt tokens. All ten SQLite exports
passed `PRAGMA quick_check` and all 38 rank windows contained kernels.
Workstation scratch at `/tmp/llmp-w7g-profiles/` holds both rank logs,
the databases, SSE logs and `summary.md`. See `clean/` for unprofiled
runs and `attempts/` for the earlier GLM prompts. The rank pairs below
follow the [same definitions](#traced-time-by-rank) as earlier waves.

| Model | Phase | 7G busy % | 7G gap ms | 7G collective % |
| --- | --- | ---: | ---: | ---: |
| GLM EXL3 | 8K C1 | 91.46/91.64 | 398.59/390.32 | 13.98/14.33 |
| GLM EXL3 | 8K C4 | 92.84/92.17 | 1207.46/1320.34 | 15.25/14.74 |
| GLM EXL3 | Decode C1 | 91.92/93.09 | 157.3/134.63 | 5.02/6.79 |
| GLM EXL3 | Decode C2 | 92.68/93.5 | 185.26/164.55 | 4.89/5.99 |
| GLM EXL3 | Decode C4 | 90.96/92.46 | 284.23/237.03 | 5.55/7.56 |
| GLM DFlash2 | Decode C1 | 88.79/86.72 | 125.83/149.03 | 4.24/4.95 |
| GLM DFlash2 | Decode C2 | 86.53/84.75 | 252.32/285.65 | 4.68/5.22 |
| GLM DFlash2 | Decode C4 | 81.36/80.09 | 385.62/411.93 | 4.61/5.59 |
| GLM NVFP4 | 8K C1 | 91.82/91.93 | 546.71/538.74 | 10.56/10.36 |
| GLM NVFP4 | 8K C4 | 91.85/91.23 | 1808.7/1946.78 | 12.31/12.15 |
| GLM NVFP4 | Decode C1 | 93.51/94.22 | 222.34/198.2 | 2.71/4.39 |
| GLM NVFP4 | Decode C2 | 93.41/94.22 | 253.84/222.4 | 3.01/4.78 |
| GLM NVFP4 | Decode C4 | 92.17/93.55 | 372.88/307.15 | 3.53/5.56 |
| DeepSeek EXL3 | 8K C1 | 92.94/92.95 | 478.27/477.22 | 11.44/11.61 |
| DeepSeek EXL3 | 8K C4 | 96.44/96.05 | 881.42/977.39 | 12.08/12.0 |
| DeepSeek EXL3 | Decode C1 | 86.03/86.36 | 304.72/297.6 | 5.45/7.43 |
| DeepSeek EXL3 | Decode C2 | 88.8/89.53 | 298.54/279.11 | 5.91/7.1 |
| DeepSeek EXL3 | Decode C4 | 88.47/89.18 | 361.62/339.33 | 7.05/7.5 |
| DeepSeek DSpark | Decode C1 | 84.35/84.47 | 362.98/360.1 | 17.63/7.52 |

### DeepSeek EXL3

Both ranks reported 40 maximum primitive fallbacks in both passes,
down from 120. Each rank launched the 20-column `HcPostNormRowsKernel`
600 times in C1 prefill and 4,851 times in C1 decode, up from seven
and zero. Each thread used 64 registers and zero local bytes.
The first C1 chunk pause measured 15.79/15.64 ms, the longest
27.51/27.80 ms versus 597 ms on rank 0 in 7E. The seven transitions
totaled 121/121 ms at C1 and 223/296 ms at C4, down from 1,346/1,343
and 850/916 ms. These are traced gaps. Clean C4 prefill still fell
to 837.26 tok/s while traced reached 1,323.31.

### GLM NVFP4 and EXL3

At both prefill widths on each rank, 328 of 656 NVFP4 grouped pipe
launches now use BF16 input and output with epilogue 2 (`GroupedGlu`).
The other 328 use BF16 input and F32 output with plain epilogue 0.
In 7E all 656 used plain F32. On rank 0 at C1, separate
`swiglu_clamp_kernel<float>` launches fell from 740 to 412.
This matches the stacked gate/up path with per-expert scales. Kernel
names identify the epilogue and types, but do not expose scale values.

Both ranks selected `llmp.decode.grouped_glu.nvfp4.scale_atoms` in
the separate `--debug-plans` run. The first 1,024-row plan on each
rank lost exactly three missing `bf16_product_input_and_result` entries
relative to 7E, the dense N-shards at components 6, 12 and 18 anchored
at `fused.prepared_fp4_product`. Both passes reported 76 remaining
missing qualifications per rank, down from 79.

Clean GLM EXL3 C4 decode reached 83.82 tok/s with four full replies.
DFlash2 measured 1.69×/1.29×/1.13× plain at C1/C2/C4. The traced C4
rate of 121.81 tok/s exceeded clean's 94.34. These single observations
do not establish a stable crossover. The 7E chunk markers totaled
163/155 ms at C1 and 628/715 ms at C4 for GLM EXL3 in 7G, versus
211/201 and 857/957 ms for NVFP4.

### DSpark and DeepSeek variability

DSpark reached 54.71 clean and 54.77 traced tok/s. Maximum gaps were
25.03/16.36 ms. Both runs accepted 104 of 117 drafted tokens, as did
7E traced. Rank 0 spent 353 ms in RDMA `Process` kernels versus 109 ms
in 7E traced. That includes waiting and cannot isolate a network cause.

A separate repeat of both DeepSeek arms (`dsrepeatlogs/`) reached
72.81 clean and 60.30 traced tok/s for DSpark, with maximum traced
gaps of 27.36/15.83 ms. Plain 8K C1/C4 reached 1,213.20/1,320.11 clean
and 1,212.08/1,324.18 traced. Plain C1/C2/C4 decode measured
29.88/49.82/79.49 clean and 28.94/45.80/74.02 traced.
The repeat reproduced 70+ tok/s only in clean DSpark. M4 stays open.
These runs lack independent quality measurements and interleaved ABBA
evidence for D-142.
