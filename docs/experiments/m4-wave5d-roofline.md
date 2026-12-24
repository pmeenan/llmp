<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Wave 5D paired EXL3 measurements

2026-12-24, 5fee88652 plus this change, spark-local on both GB10s.
These are diagnostic runs. No independent quality or D-142 qualification
is claimed. The [Wave 5A setup](m4-wave5a.md) identifies checkpoints,
rank digests, RoCE links and bandwidth accounting.

## Paired graph replay

The RDMA provider already advertises capture. The steady-state queue
copies the phase control block from staged input on every replay.
The EXL3 selected per-pair MatMulId call returned false at bind time,
so ProgramLifecycle marked the entire plan positioned and ModelRunner
suppressed capture attempts. This explains why both captures and refusals
were zero. The pointer tables are prepared on device from current IDs.
The grouped prefill product retains its separate capture policy.

One slot, context 9216, speculation off, existing TP attention and EP
experts, chunk 256. Temperature zero, streamed chat, second short request
asking for the capital of France as in W5A. Estimate decode from completion
count minus one over first-to-last visible delta time. Both response hashes
and lengths reproduced W5A. A temporary rank-0 probe saved generated IDs
after each request for exact comparisons.

| Model | W5A eager tok/s | W5D warm tok/s | Useful GB/s per rank | % of 235 |
| --- | ---: | ---: | ---: | ---: |
| GLM | 20.22 | 21.52 | 126.2 | 53.7 |
| DeepSeek | 18.11 | 19.57 | 104.4 | 44.4 |

Useful bandwidth uses the same balanced-routing weight estimate as W5A.
It excludes redundant expert reads, KV, activations and external tables.

## Matched placement fixture and CPU affinity

Both hosts ran collective_bench in TP2, EP2, PP2 order in each arm of
an ABBA run. Restrict the process to CPUs 0–4 and 10–14 (2.808 GHz
maximum) or 5–9 and 15–19 (3.9 GHz maximum). The RoCE proxy already
busy-polls and pins itself to its current CPU. Affinity here affects the
whole process. Each cell gives the two observed µs per replay, including
readback, for the slower rank. Each arm checked logits and greedy IDs.

| Placement | 8 rows, lower clocks | 8 rows, higher clocks | Decode, lower clocks | Decode, higher clocks |
| --- | --- | --- | --- | --- |
| TP2 | 117.396 / 116.742 | 113.253 / 113.578 | 116.516 / 116.141 | 112.336 / 112.839 |
| TP2 + EP2 | 138.778 / 139.474 | 132.997 / 133.508 | 138.616 / 138.952 | 131.343 / 132.028 |
| PP2 | 52.335 / 52.144 | 48.304 / 48.288 | 43.606 / 43.638 | 47.236 / 47.925 |

The PP decode reversal argues against a blanket affinity change. The
33–50% stage plus finish share in W5A was from the five-wire fixture.
It includes reduction work and cannot quantify live waiting. Independent
PP replays can overlap. The serving topology still has one pipeline stage.

## Assignment

Both MoE definitions charge one width-sized all-reduce per split. Stable
cost order originally retained the first feasible option (expert shards).
Column cuts at 1024 of 2048 and 1152 of 2304 satisfy the EXL3 tile quantum
of 128. New explicit TP imports prefer feasible column cuts on a tie.
The execution model still ranks lower cost first. Serving checks the entire
recorded assignment against one policy at a time. EXL3 tiled products now
receive -1 for a foreign slot. The pointer-table kernel clears its output
and supplies a null matrix, and grouped routing excludes it from its counts.
Other formats and indexed biases retain a valid fallback expert. The final
ownership mask still applies to products, routing weights and scales.


## Existing rank artifacts

Before skipping foreign EXL3 slots, both ranks recorded four graphs for
each model and replayed 108 GLM and 54 DeepSeek steps with zero refusals.
For long inputs prepend repeated ` test` and a newline to the same question,
request eight tokens and divide prompt count by first visible delta time.
All prompts reported zero cached tokens. W5A prompt lengths differ slightly.

| Model | Input rows | W5A tok/s | Graph change alone, TTFT s | tok/s |
| --- | ---: | ---: | ---: | ---: |
| GLM | 2051 | 102.65 | 19.839 | 103.38 |
| GLM | 8192 | 110.03 | 72.235 | 113.41 |
| DeepSeek | 2069 | 56.89 | 36.087 | 57.33 |
| DeepSeek | 8192 | 60.13 | 135.282 | 60.56 |

With the foreign-slot change each rank retained the same capture and replay
counts. All 178 generated IDs matched the graph-only arm across two short
requests and both long prompts per model. Each short GLM reply produced
50 tokens and each DeepSeek reply 23. The table reports the second short
decode and cold / warm short TTFT. A dash means no decode measurement.

| Model | Chunk | Short TTFT s | Warm tok/s | GB/s (% of 235) | 2K TTFT s / tok/s | 8K TTFT s / tok/s |
| --- | ---: | --- | ---: | --- | --- | --- |
| GLM | 256 | 7.896 / 0.417 | 24.327 | 142.7 (60.7%) | 19.238 / 106.614 | 71.236 / 114.997 |
| DeepSeek | 256 | 12.293 / 0.655 | 20.681 | 110.3 (46.9%) | 34.676 / 59.667 | 127.796 / 64.102 |
| GLM | 1024 | — | — | — | 7.352 / 278.990 | 24.147 / 339.257 |
| DeepSeek | 1024 | — | — | — | 12.502 / 165.489 | 44.250 / 185.130 |

Skipping foreign slots primarily helped decode. W5A explicitly configured
256 rows. Increasing that setting to 1024 quarters the number of full
chunks and groups more rows per expert. No global chunk default changed.
The remaining cost of EP includes remapping and masking that separate
the routed products from their reduction. The column layout allows the
shared fused prompt and cooperative decode kernels to run.

## GLM column shards and DFlash2

Re-importing the W5A source with `--tp 2 --rank R` changed 42 choices
from option 0 to 1. Elapsed time was 23m21s and 23m24s. The store retains
the original ranks alongside these content digests.

* Rank 0 `dcf94d2c072c57ec56bce72fd833d8937d5bd551862e23c8f3068cfbcec0e3ed`
* Rank 1 `61226a90da98af0ce0195a42b44401238251ac2a977fe5dd6517c84e7153485d`

Both ranks imported `incoai/GLM-5.3-Flash-DFlash2@bf582e4eacc1810f76656d1811693ff6c6737d2a`
with `--component dflash2 --target` against their original target rank,
yielding replicated artifact `6bcdc19a025f26823a9a62219e6063ca737182531dfd0b771d9c089c9c719166`.
Use the target rank's content digest for import. Drafter leaves retain
their own stage's weight and state ordinals. Both ranks need the saved
verify rows and store indices. Each recurrent owner commits its local
heads within each saved Q, K and V band. Paired execution has no history
proposer. The 256-row draft run set `history_rows = 0` explicitly, the
1024-row run used the corrected automatic policy.

| Chunk | Drafter | Short TTFT s | Warm tok/s | GB/s (% of 235) | 2051 tok/s | 8192 tok/s |
| ---: | --- | --- | ---: | --- | ---: | ---: |
| 256 | off | 6.931 / 0.195 | 30.958 | 171.4 (73.0%) | 447.939 | 760.484 |
| 256 | DFlash2 | — | 40.190 | — | 571.436 | 873.022 |
| 1024 | off | 6.903 / 0.191 | 30.457 | 168.7 (71.8%) | 610.805 | 1004.563 |
| 1024 | DFlash2 | 7.166 / 0.183 | 41.502 | — | 669.041 | 1096.154 |

Plain useful bytes per rank are 2937031168 + 476125952 + 76482330624 ×
8/288. Multi-row verify shares reads across tokens, so the one-token
bandwidth calculation does not apply to draft runs. Long-prompt TTFT
for plain 256, plain 1024 and draft 1024 was respectively 4.579 / 10.772,
3.358 / 8.155 and 3.066 / 7.473 seconds. These are single observations
with zero prompt cache hits. They do not isolate a drafter effect on prefill.

At 1024 rows the four plain and speculative responses matched exactly
on all 116 generated IDs. The drafter proposed 124 tokens in 29 units
and the target accepted 83. Each rank captured 4 graphs and replayed 108
times plain, or captured 8 and replayed 50 times with DFlash2, with zero
refusals. At 256 rows the drafter proposed 123 in 30 units and 82 were
accepted. Both short responses and 2K matched plain (108 IDs), but 8K
first differed on generated token 6. Comparing plain EP and plain TP at
256 also first differed at that token. Exact greedy equivalence does
not hold across all these arms. This model does not qualify for
`exact_verify`.

## Live collective profile

A separate GLM TP2 1024 run on both ranks covered two short requests and
2051 prompt rows under Nsight Systems with `--sample=none --cpuctxsw=none
--trace=cuda --cuda-graph-trace=node --duration=65`. Group exported
CUPTI kernel durations by nonzero graphNodeId. `Process<true>` stages data
and `Process<false>` completes the reduction, including readiness waits.

| Rank | Graph nodes | Summed kernel ms | Stage % | Finish % | Combined % |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | yes | 3673.621 | 1.795 | 8.694 | 10.489 |
| 1 | yes | 3273.154 | 2.083 | 4.072 | 6.155 |
| 0 | no | 1753.645 | 4.201 | 8.701 | 12.902 |
| 1 | no | 1719.267 | 4.298 | 7.215 | 11.513 |

Non-graph kernels include prefill, setup and eager steps. Durations can
overlap. The live profile supplies no pure wait fraction or matched W5A
live comparison. Rank 0 graph time included 1100.44 ms in
`exl3_gemv_128_pdl`, 656.03 / 359.06 ms in the two cooperative MoE kernels
and 449.80 ms of L2 prefetch. Outside graphs PromptGuKernel and PromptDown
took 355.90 and 203.35 ms. No transport tuning was enabled from this trace.

## DeepSeek column shards and DSpark

Re-importing the same `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw@deadcf390b3057d7d4b359ba26dc42fb9a071635`
source took 60m20s and 59m49s on ranks 0 and 1. Both stores retain their
W5A directories. The importer now checks available space for all pending
weight shards plus each temporary external table before writing it.
Publication replaces identical content-addressed Engram slices. Charging
both full slices simultaneously would have refused rank 1 despite room
for the actual peak.

* Rank 0 `879098b6ec8131cc81fc288064582b89a2be829834b3bf1346818e143e4ecf6d`
* Rank 1 `527ba34573a455bdb8f513435e9f9bd5b4906e64fe3aaac4c8675ca7b29e2c99`

| Chunk | Short TTFT s | Warm tok/s | GB/s (% of 235) | 2069 TTFT s / tok/s | 8192 TTFT s / tok/s |
| ---: | --- | ---: | --- | --- | --- |
| 256 | 8.967 / 0.287 | 25.925 | 126.9 (54.0%) | 10.167 / 203.511 | 32.393 / 252.896 |
| 1024 | 8.895 / 0.284 | 25.839 | 126.5 (53.8%) | 5.492 / 376.754 | 17.211 / 475.971 |

Use 2850378208 + 496724736 + 99114024960 × 6/384 bytes per rank.
Neither arm had cached prompt tokens. The 62 generated IDs matched
across both plain chunk sizes and the 256-row EP run. Both TP arms
recorded four graph captures, 54 replays and zero refusals per rank.
Eager steps fell from 43 to 13 with larger chunks.

Both ranks imported `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` from
`unsloth/DeepSeek-V4.1-Flash-1214-GGUF@d84dcdef7b153330554f89c54070152486b12b8f`
with `--component dspark_v41 --target` and their new rank digests.
The replicated ID is `cc02d2fe61af4cc53a29c14df4b21e733e0794c6c1ed3905461625f5ff1bf62a`.
The older `dspark` mapping refuses this GGUF. At 1024 rows, weights and
workspace (106.9 GiB), plans, request memory and the 6 GiB margin exceeded
112.6 GiB available on both ranks. Keep the guard intact and compare at
256 rows, context 9216.

DSpark matched all 62 plain greedy IDs with zero prompt cache hits.
Each rank captured 12 graphs and replayed 39 times with zero refusals.
The target accepted 30 of 60 proposals in 28 speculative units. Short
TTFT was 9.586 / 0.288 s, warm decode **12.820 tok/s** versus plain
25.925. Long TTFT was 10.371 / 33.422 s (199.493 / 245.106 tok/s).
This single 23-token run lost throughput with 12 captures and 39 replays.
The DSpark performance gap remains open under Rule 11. Profile warm, long
replies to separate capture costs from steady-state decode before recommending
a decode policy.

## Checks

Both Sparks built llmp and llmp-runtime with spark-local. On each host
the planner partition (57), GGML sharded step (5), pair protocol (5),
pair conductor (16), import writer (85), external Engram (12) and part
slicer (11) tests passed. GPU checks covered the EXL3 generic source,
routed MatMulId and grouped edge cases. After removing the temporary
generated-ID probe and rebuilding, two additional GLM TP2 1024 DFlash2
requests returned HTTP 200 (50 tokens each, warm 41.209 tok/s).
