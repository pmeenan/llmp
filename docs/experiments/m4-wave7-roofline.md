<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Wave 7C two-Spark roofline diagnostics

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
Clean rows measure Wave 7C without profiler overhead. Each cell is a single
observation. There is no independent quality comparison, repeated interleaved
ABBA, confidence interval or D-142 qualification here.

## Throughput

| Model | Run | 8K C1 | 8K C4 | Decode C1 | C2 | C4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GLM EXL3 | 7A traced | 652.14 | 1146.96 | 29.66 | 49.84 | 74.39 |
| GLM EXL3 | 7C traced | 1390.09 | 1737.56 | 32.24 | 52.69 | 83.65 |
| GLM EXL3 | 7C clean | 1392.70 | 1745.53 | 33.94 | 53.17 | 85.27 |
| GLM DFlash2 | 7A traced | — | — | 29.67 | 40.56 | 67.19 |
| GLM DFlash2 | 7C traced | — | — | 41.85 | 47.42 | 75.91 |
| GLM DFlash2 | 7C clean | — | — | 48.14 | 48.71 | 89.15 |
| GLM NVFP4 | 7A traced | 579.61 | 845.75 | 16.24 | 27.07 | 41.92 |
| GLM NVFP4 | 7C traced | 813.26 | 977.36 | 17.08 | 28.52 | 43.18 |
| GLM NVFP4 | 7C clean | 809.28 | 977.03 | 18.02 | 30.18 | 47.27 |
| DeepSeek EXL3 | 7A traced | 440.66 | 549.82 | 23.13 | 35.21 | 50.10 |
| DeepSeek EXL3 | 7C traced | 953.93 | 1159.17 | 27.66 | 43.27 | 71.67 |
| DeepSeek EXL3 | 7C clean | 963.94 | 1179.04 | 31.47 | 52.68 | 80.05 |
| DeepSeek DSpark | 7A traced | — | — | 39.15 | — | — |
| DeepSeek DSpark | 7C traced | — | — | 42.31 | — | — |
| DeepSeek DSpark | 7C clean | — | — | 55.36 | — | — |

Traced 8K C1/C4 rose 2.13×/1.51× for GLM EXL3, 1.40×/1.16× for
NVFP4 and 2.16×/2.11× for DeepSeek. The table uses the final build for
every arm, with clean runs first. Earlier clean observations on the base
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

| Model | Phase | 7A busy % | 7C busy % | 7A gap ms | 7C gap ms | 7C collective % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GLM EXL3 | 8K C1 | 55.4/55.1 | 86.92/87.11 | 5602.74/5640.37 | 770.94/759.6 | 13.52/14.07 |
| GLM EXL3 | 8K C4 | 74.91/74.17 | 92.61/92.07 | 7169.17/7379.83 | 1393.59/1494.91 | 14.34/14.39 |
| GLM EXL3 | Decode C1 | 89.94/84.97 | 90.81/92.96 | 213.69/319.15 | 179.62/137.56 | 4.06/7.24 |
| GLM EXL3 | Decode C2 | 90.31/86.79 | 91.81/92.66 | 244.96/333.91 | 195.76/175.61 | 5.39/6.42 |
| GLM EXL3 | Decode C4 | 87.43/87.31 | 90.43/92.19 | 425.82/429.86 | 288.25/235.27 | 5.87/7.8 |
| GLM DFlash2 | Decode C1 | 63.88/62.33 | 79.47/78.22 | 766.85/799.89 | 309.02/327.82 | 5.11/6.29 |
| GLM DFlash2 | Decode C2 | 88.04/78.79 | 86.84/83.22 | 371.46/658.96 | 349.66/445.96 | 5.77/7.04 |
| GLM DFlash2 | Decode C4 | 76.71/75.54 | 86.31/83.21 | 873.57/917.61 | 454.6/557.48 | 6.76/7.53 |
| GLM NVFP4 | 8K C1 | 57.03/56.93 | 82.26/82.4 | 6072.94/6087.29 | 1787.43/1772.46 | 9.13/9.15 |
| GLM NVFP4 | 8K C4 | 73.12/72.69 | 86.76/86.43 | 10413.48/10581.47 | 4438.15/4550.7 | 9.0/9.02 |
| GLM NVFP4 | Decode C1 | 89.92/86.12 | 90.9/90.9 | 390.82/538.33 | 335.8/335.49 | 3.43/3.9 |
| GLM NVFP4 | Decode C2 | 88.89/85.55 | 88.41/88.68 | 516.83/672.37 | 512.11/500.06 | 3.5/4.43 |
| GLM NVFP4 | Decode C4 | 84.75/83.41 | 83.59/85.75 | 916.93/997.39 | 957.72/831.94 | 4.03/7.01 |
| DeepSeek EXL3 | 8K C1 | 70.35/70.29 | 83.14/83.25 | 5511.12/5523.33 | 1447.78/1438.24 | 12.92/12.12 |
| DeepSeek EXL3 | 8K C4 | 87.1/87.16 | 94.98/94.67 | 7687.62/7655.26 | 1418.21/1507.66 | 12.4/12.5 |
| DeepSeek EXL3 | Decode C1 | 85.9/82.13 | 88.6/89.09 | 384.09/486.5 | 259.54/248.39 | 6.85/8.26 |
| DeepSeek EXL3 | Decode C2 | 86.24/83.58 | 87.82/89.33 | 492.29/587.38 | 354.58/310.74 | 8.02/10.33 |
| DeepSeek EXL3 | Decode C4 | 78.51/79.48 | 88.46/89.36 | 1080.87/1031.92 | 405.86/373.97 | 8.68/10.16 |
| DeepSeek DSpark | Decode C1 | 64.82/62.21 | 62.75/63.13 | 1141.19/1225.73 | 1118.07/1106.54 | 7.55/15.74 |

`/tmp/llmp-w7c-profiles/` is temporary workstation scratch. Each arm
has both rank logs and SQLite exports, both configurations and the full
client SSE log. Clean logs are in `clean/`, earlier runs in `attempts/`.
All ten final databases passed SQLite quick checks with kernel activity
in all 38 rank windows. The harness terminated each server after the last
request. Reported rates use complete client windows, excluding shutdown.

## Where time went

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

## Remaining headroom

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
