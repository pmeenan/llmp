<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M4 W5A two-Spark EXL3 bring-up

2026-12-24, bc40f9edb plus W5A, spark-local on both GB10s. These are
first observations. Independent reference quality checks and interleaved
performance qualification remain open.

## Persistent inputs for the next runs

Both hosts read the mounted NAS directly. Run `llmp import SOURCE --store
~/.local/share/llmp/m4-pair-store --tp 2 --rank R --no-archive-event` once
per rank, GLM first. Sources under `/mnt/llm/checkpoints/hf/` were

- `Mia-AiLab/GLM-5.3-Flash-EXL3-v2-4bpw@d07468e7a82c6e9949cdb6c2a81eae530fa89d74`
- `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw@deadcf390b3057d7d4b359ba26dc42fb9a071635`
- Automatically resolved Engram shards 47 and 48 from
  `deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522`.

| Object | spark, rank 0 | spark-b, rank 1 |
| --- | --- | --- |
| GLM | `e816a38ab2acbdc3b3cd75dbd58e06231448a920915402ff1a36096a508bd403` | `9bc2668adaedcbd5e3a7681eaacd14c872653a3674dc3c3ca263b2d366ff971b` |
| DeepSeek | `8f3b50f0583bd9164e645a5feb61b328ed35f3b8f73d04eee5790ec0a8ba9386` | `8deca8cd22f9dbc6e221be6e4853ced46827d395301682e43c25f825355c2b8c` |
| shared-tables (sorted locally) | `2e76ba3bdd551eb87d837917c6f789226ad64fd8d396f2ddd5138e42bf281512` | `9320b97f5374ccf78ed3c2d7d3949c881247d516be013a092c8af2ba7e233c2a` |
| shared-tables | `e2ef8cf7acfd091aae7b3899ae633954766a35b8ea5362408c1015a0d83f078b` | `d51ccc81944c2eb9688b75c1cccc2cda78db95706d4bdee61eacea6b1b6abf23` |
| GLM import | 25m55s | 25m43s |
| DeepSeek import | 60m13s | 60m16s |

The real `--tp 2` assignments combine split attention with **expert
parallelism** (144/288 and 192/384 experts per rank). Each DeepSeek rank
also owns about 95 GiB of disk-backed tables. Compute hashes in global
coordinates, then subtract the first real row of the local head range.
Planning pads to the longer half. Using the padded stride as the hash base
would shift lookups. Another failure produced NaNs at grouped MQA `wo_a`.
The input split by group must be gathered before multiplying by the
column-sliced local weight. Generic model traffic estimates still need to
account for these layout-dependent gathers.

## Chat and activation

Use [dev_pair](../runtime-serving.md) with RDMA on rocep1s0f1 and
roceP2p1s0f1, rank 0 at 10.100.208.2 and rank 1 at 10.100.208.1, control
port 18758. Both aliases used one slot, context 9216, prefill chunk 256,
speculation off. Streamed loopback `/v1/chat/completions` at temperature
zero, including usage. Two uncached short requests asking “What is the
capital of France? Reply with the name only.” returned Paris on each model.
SHA-256 prefixes of reasoning concatenated with content repeated exactly.

| Model | Prompt / completion tokens | SHA prefix | First / warm TTFT (s) | First / warm elapsed (s) | Warm decode (tok/s) |
| --- | --- | --- | --- | --- | --- |
| GLM | 25 / 50 | bf62ca83f8dc729e | 8.101 / 0.599 | 10.949 / 3.073 | 20.22 |
| DeepSeek | 43 / 23 | c89c547fb84afa34 | 10.788 / 0.887 | 12.625 / 2.160 | 18.11 |

First GLM load took 6.407 s. First DeepSeek load replaced GLM in 8.701 s.
Warm requests reused the active model without reloading. Decode estimates
divide completion count minus one by first-to-last visible SSE delta time
(2.423 and 1.215 s), including reasoning. Hidden delimiters can skew this.

| Model | Uncached prompt tokens | First visible delta (s) | Activation deducted (s) | Effective prefill (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| GLM | 2050 | 19.971 | 0 | 102.65 |
| GLM | 8191 | 74.440 | 0 | 110.03 |
| DeepSeek | 2068 | 45.038 | 8.690 | 56.89 |
| DeepSeek | 8191 | 136.229 | 0 | 60.13 |

Prefill includes request processing and first-token work. GLM's 2K
observation preceded the DeepSeek fixes. At 8K GLM hit the 32-token limit
during reasoning and DeepSeek answered Paris. Total times were 77.230 and
138.776 s. Peak host used memory from spark-job was 94,194,167,808 /
93,073,498,112 bytes for GLM alone and 130,872,840,192 / 130,999,103,488
bytes for the full run (rank 0 / 1). These include other host use.
Runtime accounting per rank was 76.04 GiB GLM or 97.76 GiB DeepSeek plus
9.15 GiB fixed.

Temporary timing probes recorded activation totals. A separate driver
called Activate on the pair before chat, starting with GLM in 6.353 s.

| Prior context | GLM → DeepSeek (s) | DeepSeek → GLM (s) |
| --- | ---: | ---: |
| Empty, first cycle | 8.563 | 8.200 |
| Empty, second cycle | 8.605 | 8.176 |
| Short chat | 8.701 | 8.205 |
| 8191 prompt plus 32 GLM or 16 DeepSeek completion tokens | 8.690 | 8.187 |

Activation alone met the 10 s target and 20 s bound in these observations.
Lazy restoration and fresh prefill are outside this timer. Repeating the
8K GLM request after DeepSeek showed zero cached tokens, 79.115 s TTFT
and 80.767 s elapsed. This leaves the resumed-conversation goal unverified.

## Placement experiment

The paired importer and runtime use a single pipeline stage. To isolate
placement, run `collective_bench R tp2`, then `ep2`, then `pp2` on both
hosts in the same exclusive window. All use the same two-layer width-32
F32 transformer with four Q8_0 experts, top two routed. EP splits attention
by heads and MoE by expert. PP assigns one layer per rank. Every pass
compares against the whole graph (absolute logit error at most 0.002,
exact greedy IDs). After ten warmups, average the slower device time of
each of 100 captured replays including output readback.

| Placement | Wires | 8-row logits µs / tok/s | One-row greedy at past 8 µs / tok/s | Effective decode GB/s per Spark (% of 235) |
| --- | ---: | ---: | ---: | ---: |
| TP2 | 5 | 113.140 / 70708.76 | 113.222 / 8832.17 | 1.015 (0.43%) |
| TP2 + EP2 | 5 | 133.266 / 60030.35 | 135.951 / 7355.57 | 0.845 (0.36%) |
| PP2 | 1 | 48.313 / 165588.14 | 47.560 / 21026.07 | 2.417 (1.03%) |

Independent replays allow pipeline overlap. PP numbers cannot predict
serial autoregressive throughput. The tiny fixture fits in cache.
Effective bandwidth counts useful matrix bytes once per token averaged
across ranks (98,304 attention + 13,056 experts + 512 router + 3,072
output). GB10 counter access was denied by Nsight. None of these rates
measure physical DRAM traffic.

For live decode, estimate bytes from local layer and head group used bytes
plus the routed fraction of expert bytes, assuming balanced routing and
one read. Exclude embedding, Engram lookups, activations and KV traffic.
GLM gives (3267590656 + 476125952 + 76329050112 × 8/288) × 20.22,
about 118.6 GB/s (50.5%). DeepSeek gives (3293008352 + 496724736 +
98872197120 × 6/384) × 18.11, about 96.6 GB/s (41.1%).

Separate Nsight Systems CUDA graph node traces sum device kernel durations
per replay over all 109 captured launches including warmups. Each cell is
stage / finish / all kernels in µs. Finish includes readiness waits and
reduction or copy. These timings include tracing overhead.

| Placement | Prefill rank 0 | Prefill rank 1 | Decode rank 0 | Decode rank 1 |
| --- | --- | --- | --- | --- |
| TP2 | 16.43 / 28.16 / 124.47 | 17.13 / 29.26 / 125.56 | 18.22 / 25.08 / 119.73 | 18.06 / 54.04 / 144.04 |
| TP2 + EP2 | 17.20 / 25.93 / 142.24 | 17.28 / 31.68 / 147.15 | 17.71 / 28.02 / 139.23 | 17.73 / 35.29 / 141.87 |
| PP2 | 3.42 / 8.85 / 56.62 | 3.16 / 3.57 / 54.97 | 3.34 / 14.23 / 50.48 | 3.22 / 3.10 / 42.63 |

The five exchanges consumed 33–50% of summed decode kernel time. Hybrid
execution also raised rank-0 decode kernel count from 62 to 74 per replay
with the same wire count. Investigate completion waits and expert routing
overhead separately. Live serving recorded zero captures (GLM 14 prefill
and four decode plans, DeepSeek 34 and five). Profile eager dispatch and
the grouped gathers on real weights before choosing a placement from these
fixture results.
