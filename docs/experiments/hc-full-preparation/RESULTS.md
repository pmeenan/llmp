<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Full Sinkhorn HC preparation: U7a results (2026-10-30)

The complete preparation recipe passes its native focused controls and all
27 prospectively registered legacy regression triplets. Mixing reductions,
weighted normalization and carry storage now admit positive widths, stream
counts and rows within checked physical extents, with positive U32
iterations. Qualified four-stream kernel bodies and launch geometry remain
unchanged. This is bounded operator qualification; no new-shape throughput
or whole-model speed claim follows.

## Correctness and ownership

Spark B's native touched build passes. The focused set passes 19/19 without
skips: nine lowering/selection/storage tests, two component tests and eight
GPU tests. New cases cover the independent reference outputs, changed-input
capture replay, 65-stream mixing, widths beyond the previous corridor,
1,025 iterations, primitive-to-production-fusion selection, independent
owner carry consumers (including actual HcPost), nonfinite classification,
65,537 logical rows, output canaries and one-byte-short activation funding.
F32/F16/BF16 weights are included. U32 iteration endpoints are constructed
and lowered without executing an impractically long loop.

Finite reference comparisons use the frozen `2e-5 * max(1, abs(reference))`
bound; generic nonfinite matrix controls use the frozen classification and
absolute 1e-6 recurrence bound. Direct/captured replay and the existing
legacy helper/owner comparisons remain exact. No test bound changed.

The first baseline collector build found two required explicit integer
conversions. The first candidate build found obsolete unused constants;
the next found an array supplied to the selection test's vector-valued
option. These were fixed before execution, with corresponding explicit
checked conversions in native validation/tests. Production arithmetic was
unchanged by these build fixes. Failed build logs and source manifests
remain with the raw evidence. The successful jobs were
`hc-full-baseline-build2`, `hc-full-candidate-build3` and `hc-full-screen`;
each completed through the installed supervisor and its positive wait.

## Every registered triplet

Each row is baseline-before / candidate / baseline-after, using each
process's median of seven timed samples after four warmups. All 81
collectors completed: 567 measured samples and 324 warmups. Every captured
replay and timed batch reproduced its direct logical output, and all
cross-arm output hashes matched. Each process captured 64 full mix/pre
pairs and replayed them 64 times per sample.

The ratio is candidate / mean(bookends); movement is
abs(after - before) / mean(bookends). Every row independently passes ratio
<=1.10 and movement <=10%. The largest ratio is **1.005351** and largest
movement **2.4107%**. No failed triplet was excluded or rerun.

| Width × rows | Weights | Triplet | Before µs | Candidate µs | After µs | Ratio | Movement |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 × 1 | F32 | 1 | 8.293344 | 8.274742 | 8.293274 | 0.997761 | 0.0008% |
| 256 × 1 | F32 | 2 | 8.284227 | 8.288368 | 8.280953 | 1.000698 | 0.0395% |
| 256 × 1 | F32 | 3 | 8.271257 | 8.315289 | 8.270812 | 1.005351 | 0.0054% |
| 256 × 1 | F16 | 1 | 7.743602 | 7.746031 | 7.749547 | 0.999930 | 0.0767% |
| 256 × 1 | F16 | 2 | 7.753469 | 7.747047 | 7.771984 | 0.997980 | 0.2385% |
| 256 × 1 | F16 | 3 | 7.929031 | 7.732656 | 7.740164 | 0.986988 | 2.4107% |
| 256 × 1 | BF16 | 1 | 7.743610 | 7.766008 | 7.753586 | 1.002247 | 0.1288% |
| 256 × 1 | BF16 | 2 | 7.749078 | 7.731086 | 7.730695 | 0.998863 | 0.2375% |
| 256 × 1 | BF16 | 3 | 7.748039 | 7.746101 | 7.785680 | 0.997327 | 0.4846% |
| 4096 × 4 | F32 | 1 | 13.836187 | 13.873594 | 13.919094 | 0.999708 | 0.5974% |
| 4096 × 4 | F32 | 2 | 13.863976 | 13.891109 | 13.855125 | 1.002277 | 0.0639% |
| 4096 × 4 | F32 | 3 | 13.922156 | 13.842039 | 13.852641 | 0.996734 | 0.5006% |
| 4096 × 4 | F16 | 1 | 13.651969 | 13.594352 | 13.625836 | 0.996734 | 0.1916% |
| 4096 × 4 | F16 | 2 | 13.619703 | 13.612953 | 13.605320 | 1.000032 | 0.1057% |
| 4096 × 4 | F16 | 3 | 13.607359 | 13.648828 | 13.593336 | 1.003565 | 0.1031% |
| 4096 × 4 | BF16 | 1 | 13.624305 | 13.636789 | 13.597727 | 1.001894 | 0.1953% |
| 4096 × 4 | BF16 | 2 | 13.607844 | 13.624437 | 13.620414 | 1.000757 | 0.0923% |
| 4096 × 4 | BF16 | 3 | 13.606774 | 13.646961 | 13.624844 | 1.002288 | 0.1327% |
| 8192 × 16 | F32 | 1 | 34.101985 | 34.045618 | 34.077860 | 0.998700 | 0.0708% |
| 8192 × 16 | F32 | 2 | 34.133311 | 34.111805 | 34.060780 | 1.000433 | 0.2127% |
| 8192 × 16 | F32 | 3 | 34.102555 | 34.219891 | 34.076374 | 1.003826 | 0.0768% |
| 8192 × 16 | F16 | 1 | 33.609577 | 33.644281 | 33.607516 | 1.001063 | 0.0061% |
| 8192 × 16 | F16 | 2 | 33.683147 | 33.812437 | 33.618376 | 1.004805 | 0.1925% |
| 8192 × 16 | F16 | 3 | 33.643726 | 33.693600 | 33.662710 | 1.001200 | 0.0564% |
| 8192 × 16 | BF16 | 1 | 33.613063 | 33.661280 | 33.764586 | 0.999182 | 0.4498% |
| 8192 × 16 | BF16 | 2 | 33.684697 | 33.694603 | 33.735227 | 0.999544 | 0.1499% |
| 8192 × 16 | BF16 | 3 | 33.678085 | 33.708539 | 33.739094 | 0.999999 | 0.1810% |

Paid fixture bytes include inputs, encoded weights, output and mixing
partials; separate launch scratch is zero in both arms. These are operator
fixtures, not model memory requirements.

| Width × rows | F32 fixture bytes | F16/BF16 fixture bytes |
| --- | ---: | ---: |
| 256 × 1 | 130,816 | 81,664 |
| 4096 × 4 | 2,020,352 | 1,233,920 |
| 8192 × 16 | 6,212,096 | 4,639,232 |

## Provenance

Both arms ran on Spark B (`spark-56f5`), NVIDIA GB10, driver 580.178.04,
CUDA driver API 13000 and runtime 13040, using pinned SDK
`aarch64-8486b6bf58a61039`. Timing ran alone under one exclusive supervised
job, bounded at 600 seconds; its nine case steps completed in 7–18 seconds
each. Builds and functional checks used shared supervised jobs.

The baseline materializes `ed1fad07` plus the standalone Sinkhorn spike
from the saved index, with only the identical new collector and CMake
target added. The candidate applies the reviewed full-preparation delta.
Complete source manifests were verified before and after both builds.
The warm checkout's Git metadata was retained; the manifests below identify
the compiled source content. Prepared-source lock checks ran during both
builds. No IQ/MMQ candidate source, MX import/layout delta or build-directory
copy entered either arm.

- Frozen pre-run protocol SHA-256:
  `435fb3237107ea13a7175d116b8a4d0eb4cbff0075e77f417fba56a69cfdcc78`.
- Identical collector SHA-256:
  `4d85973cb74322599f2f8678c0e5d3facea62546fe695aa326e38839848710d8`.
- Baseline complete source-manifest SHA-256:
  `fdbacd6cb5808d9526d6f2ab2f56e204c7eea45dd8228d114cef17a527d26090`.
- Candidate complete source-manifest SHA-256:
  `25dde3ff5d8277ffa50e0afdd7dfe9c8a209b3ec5fcd276db71b3b05f21c1103`.
- Baseline executable SHA-256:
  `3528a12c8a5224c126edcc86c3c7f716a0efa2c9a042dda66fbfac8fe12a282e`.
- Candidate executable SHA-256:
  `9b717ba3be4df05707a069a89a228c2e6d10b2bb171694900be2a68f822ff046`.
- Baseline registry digest:
  `ec84631470553993786939d8522de542daa79eb4a31ca8b5575ebcf3a1a631a8`.
- Candidate registry digest:
  `401a716097ec012aaea2285a8a20521dcf7acfc03fcd7fa0cc304a87c23dacec`.

Raw samples, all failed/successful supervisor logs, receipts, source
manifests, build inventories and retained executables remain outside Git
under workstation `/tmp/llmp-hc-full-run` and Spark B
`/home/pmeenan/scratch/llmp-hc-full-20261030`; supervisor records also live
under the installed job directory. The aggregate tables and provenance
above remain useful after milestone cleanup removes those raw artifacts.


## Main integration gate

Main's complete native builds pass on both Sparks, with the reviewed IQ1
and MXFP8 slices integrated. The shared set covers all 4,060 identities.
Its first run passed 4,059 and exposed an outdated negative fixture that
sent the correctly refused Q8 HC-mix construction to an allocation helper.
The fixture now asserts null construction and separately tests a forged
invalid descriptor; all 22 Dsv4FastTest cases pass after rebuilding that
binary. Production admission and arithmetic were unchanged by this repair;
the original crash log and XML remain with the raw evidence.

The exact 80-case affected-model union passes with no failures or skips:
40 Qwen3.8 on A, 35 DeepSeek/DSpark and five Gemma 26B-A4B GGUF on B.
Local host-locked checks pass for changed-source formatting, pinned
REUSE/headers (2,669 files), portability boundaries (745 files), and 131
freshly rebuilt CPU lowering/component/IR cases.

Both hosts match the integrated 54-file source manifest SHA-256
`1f9ece2d323df2f58704d84d1a3dd2a6a80887faa44a74d0626845b53cb9526d`.
The exact-80 XML audit SHA-256 is
`0260ac0f028f192a9aba76703c2b41c9f0fae4c66c7b84d7478af81eb0b7a6e9`;
these receipts and the shared-repair audit remain under workstation
`/tmp/llmp-m35-orchestrator-W5cvJM/`. This completes the slice's integrated
gate without adding a new-shape throughput or whole-model speed claim.
