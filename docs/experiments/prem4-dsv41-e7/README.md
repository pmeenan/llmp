<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DeepSeek-V4.1 routed MoE decode on GB10

A is the runtime from `7269fef7e`. B is the initial E7 build. C is the
review revision with separate even and odd TFQ6 bias corrections, an
acquire fence on the winning warp and the original executor prefetch
policy. Results for B below are historical. They do not qualify C.

## Workload and byte accounting

On 2026-12-23 the two artifacts in `spark:~/llmp-e6-store` had the
following inventories. For each index, sum `slice_bytes` for every slice
of every expert array and multiply by 6/384. This gives the expected bytes
for uniform top-6 selection over 40 layers. Actual traffic depends on routing.
The single array-level representative slice size can differ from that mean.

| Artifact | Uniform top-6 bytes |
| --- | ---: |
| TFQ-Micro **1.00 bpw** `500eddf4efc315d9d58bb4765c889c9536fb4f404136f73e6f4616720f874067` | 1,073,410,560 |
| Mia `e8c85a719a555e9ca43cd0a244209fc0ebf1131c7f85d00dff2c9c73b0bf7e8c` | 1,656,210,240 |

The [E6 identity collision](../prem4-dsv41-e6/README.md) explains why
the first ID also appears in historical 1.15 bpw measurements.

## Operator screen

Run `benchmarks/llmp_exl3_w4a_bench --mixed-decode` on an exclusive GPU.
The benchmark uses 5120 input channels, 2304 intermediate channels, one
token and six distinct experts in the initial screen. The review screen
also runs two and four tokens with disjoint selections. The 144 synthetic experts approximate the
rate histograms of the two inventories. Each CUDA event interval spans 48 launches
over 24 sets, with nine intervals after 24 warmup launches.
Effective bandwidth counts the actual packed bytes and side arrays in
the benchmark. It excludes activations, scratch and cache traffic.

The initial threshold for moving to full-model measurements was
180 GB/s on each operator. The baseline is the unmodified kernel code at
`7269fef7e` with the same benchmark added. Iteration builds target SM 121.

### Initial results on spark, 2026-12-23

Three interleaved ABBA rounds in the exclusive job `e7pairabba`.
A is the baseline and B the candidate. Each cell gives the median
effective GB/s of the nine event intervals in one process. Rotation sizes
were 992,157,696 bytes for EXL3 and 643,309,056 bytes for TFQ6.

| Operator | Round | A | B | B | A |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mia mixed K2 | 1 | 129.39 | 192.66 | 189.09 | 129.44 |
| Mia mixed K2 | 2 | 129.78 | 194.03 | 182.95 | 135.63 |
| Mia mixed K2 | 3 | 135.80 | 194.73 | 188.36 | 129.29 |
| TFQ6 1.00 bpw mix | 1 | 102.05 | 169.65 | 163.86 | 102.44 |
| TFQ6 1.00 bpw mix | 2 | 101.33 | 169.53 | 169.46 | 104.77 |
| TFQ6 1.00 bpw mix | 3 | 104.83 | 162.78 | 169.67 | 100.35 |

Across the six process medians in each arm, EXL3 rose from 129.61 to
190.88 GB/s and TFQ6 from 102.25 to 169.50 GB/s (rounded).
EXL3 clears the initial 180 GB/s operator floor. TFQ6 misses it. The
follow-up authorized full-model testing in light of a separate estimate
of roughly 170 GB/s at 1.00 bpw. This experiment did not establish a
hardware ceiling.
These are isolated kernels with synthetic contents. No model throughput,
quality, token agreement or performance qualification follows from them.


### Dispatch and resource use

`cuobjdump --dump-resource-usage -arch sm_121` on the Spark-native CUDA
objects gave the following per-thread resources for the 128-thread CTAs.

| Kernel | Registers | Stack bytes | Local bytes |
| --- | ---: | ---: | ---: |
| EXL3 mixed A, four warps, maximum K2 5 | 80 | 0 | 0 |
| EXL3 mixed B, four warps, maximum K2 5 | 80 | 0 | 0 |
| TFQ6 GateUpSplit | 80 | 0 | 0 |
| TFQ6 DownFinish | 80 | 0 | 0 |

EXL3 computes maximum rates independently for gate/up and down at bind.
Unknown or higher maxima use the full decoder. The single-token low-rate
grid directly addresses slots when it has at least two CTAs per SM. The
short path avoids run grouping, uses global activations and consumes the
rotation kernel's counter reset. The packed one-bit path reads four tiles
per warp. Vector pairs cover K2 3 through 5, including one 27-bit window
for K2 3. Prefetch depths four and three incurred stack traffic. Depth two
and direct slot addressing met the resource target. Early split experiments
with depth three reached about 175 GB/s for split two versus 166–169 GB/s
for split one. With the overlapping extract they reached 181 versus 175.
With the final direct-slot implementation, one split reached 187.94 and
187.69 GB/s against 186.19 and 186.98 GB/s for two in job `e7s5`.

TFQ6 prepares rotated input blocks once per slot and projection. Two warp
pairs split K blocks, then each pair splits even and odd column tiles.
B subtracted the entire integer bias on the even warp. In C each warp
applies its own correction before scaling. Rates 1 through
4 need no fine-bit decode. Rates 5 through 10 stage fine bits in registers, with separate bit planes
for three-bit refinement. Two column tiles are unrolled at a time.
Consecutive CTAs walk the rows of one expert. Slot counts above the CUDA
grid-y limit retain the original slot-major launcher.
Other rates and misaligned vectors retain the general decoder. The last
gate/up producer quantizes the activated values. The last down producer
reads the slots in ascending order. At this shape the extra workspace
costs 85,264 bytes before alignment (588 blocks of 144 bytes and 148
counters). The three-plane rate-3 shared-memory transpose measured
148–152 GB/s in the follow-up screen, below direct word loads. Staging
fine bits in registers and reversing grid order reached 166 GB/s. Several
alternative K partitions failed the existing CPU error threshold and
were discarded.

### Workspace and prefetch policy after review

Let T be the number of tokens, S = T × top_k, H the hidden width and F
the intermediate width. Round each allocation separately to 256 bytes.
The selected call needs 4SF and 4SH bytes for intermediate and down
values, plus 4S for each strided routing input (IDs and weights).
Only dp4a with S ≤ 65,535 also allocates the following auxiliary buffer,
rounded as a whole. Persistent descriptors are separate.

```text
144 × S × (2H + F) / 128       input and activated blocks
  4 × (SF + TH) / 128          completion counters
  4 × SF if F > H, else 0      up values when down storage is too small
```

Each 144-byte block holds 128 quantized bytes, an FP32 scale and two
integer corrections with alignment padding. Splitting the correction
does not increase the allocation. Planning and launch share the same
slot limit. The launch checks PDL eligibility once per kernel and device.

C restores the executor's original policy. The proposed four-microsecond
cap would exclude the 2.45 MB prefetch that saved 35.8–36.3% in the
separate L2 screens (`e7pairabba`, `e7finalscreen`). Neither Mia trace
showed a route-window stall. The isolated MoE benchmark bypasses the
executor.

### Initial functional checks

Spark job `e7pairtest` passed six TFQ6 tests, six EXL3 mixed tests,
36 EXL3 selection tests and five L2 prefetch tests. The L2 benchmark also
passed in `e7pairabba`. Coverage includes all 12 rates across mixed
gate/up/down projections,
poisoned scratch, graph replay, invalid TFQ6 expert IDs, low and full
EXL3 rates and the four-warp path. The source lock and receipt passed.
The focused dependency audit checked 274,839 inputs across 852 outputs.
The complete Spark-native build passed in `e7pairfull`. All 24 matches
of `ctest -R sources --output-on-failure` passed in `e7pairtest`, including
the full dependency closure and five source-labelled tests.

The complete build exposed stale test-fixture memory estimates at the
baseline revision. Legacy compiler inventories now pay for the larger
tensor, format, root, keyed descriptor and operand structures. The serving
fixture also charges the larger LLM owner. The Qwen HC fixture now reserves
16 MiB of scratch and checks the total fixed, cuBLAS and persistent demand
against its original 192 MiB device budget. All six HC step-program tests
passed in `e7hc`. The EXL3 selection fixtures now supply complete tensor
shapes for their synthetic operands.


## Initial full-model protocol

A and B are
Spark-native builds targeting SM 121. The old TFQ6 directory name above
failed the current identity check. Recomputing the identity from the
unchanged manifest, including its 40 `.tffp6` sources, gives
`aacf143f294996ca2a90735a2c059fd86e672f4d9daa8c4b499c19c66d44ecef`.
Both arms use the same hardlinked files under this name. Native
`llmp verify --allow-hardlinks --external-table-root ~/llmp-e6-store`
checked 19 shards, 47,883 chunks and both external tables, 281,673,501,590
bytes in total, with zero unverified tables (job `e7verify`). Mia retains
its original identity.

For each artifact run three ABBA blocks in a single exclusive timing job,
with a new runtime process for each prompt, `chat --fresh --plain`,
temperature zero, context 4096, prefill chunk 1024 and one slot. Run the
41-token sky prompt with 64 generated tokens and the 110 repetitions of
the E6 fox sentence (1,131 prompt tokens) with 128 generated tokens.
Check Mia once per arm and prompt with default speculation separately.
Use `tools/parity_gate.py --equiv-bound 0.01` on report times. Prefill
counts the full prompt and decode counts generated tokens after the
first. The wall cross-check uses all generated tokens divided by time to
first token plus decode time, including model activation. Compare all
prompt and generated IDs for TFQ6.

The E6 value 0.818 measures history acceptance on the fox prompt.
For an independent GSM8K spot check, use the first 22 records in the
OpenAI grade-school-math main test split (1,319 lines, SHA-256
`3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`).
Use fresh greedy Mia turns with `--plain`, a 768-token generation budget,
no examples and the instruction “Solve the following math problem. Keep
your reasoning concise and end with #### followed by only the numerical
answer.” Count a stopped response if the last number in the answer,
ignoring thousands separators, equals the numeric reference. Count
truncations as misses. The requested threshold of 0.818 requires 18 of
22. This small sample cannot establish full-test accuracy.

### End-to-end results

Job `e7time2` completed all 48 primary runs. Its separate default-mode
probe failed afterwards. The table shows geometric mean tok/s by arm,
B/A ratios and 95% Student-t intervals over three paired block log ratios.
The lower limit column is the one-sided bound. The comparator here is
the baseline commit, so this assesses E7 regression risk only.

| Model | Prompt/gen | Phase | A | B | Ratio | Two-sided CI | Lower limit | Gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| TFQ6 | 41/64 | prefill | 78.499 | 79.151 | 1.0083 | 0.9764–1.0412 | 0.9866 | unresolved |
| TFQ6 | 41/64 | decode | 17.401 | 18.495 | 1.0629 | 1.0575–1.0683 | 1.0592 | faster |
| TFQ6 | 41/64 | wall | 6.034 | 6.173 | 1.0230 | 1.0200–1.0260 | 1.0209 | faster |
| TFQ6 | 1131/128 | prefill | 325.101 | 325.698 | 1.0018 | 0.9898–1.0140 | 0.9937 | parity |
| TFQ6 | 1131/128 | decode | 16.957 | 17.988 | 1.0608 | 1.0478–1.0740 | 1.0520 | faster |
| TFQ6 | 1131/128 | wall | 7.287 | 7.535 | 1.0341 | 0.9930–1.0768 | 1.0060 | parity |
| Mia | 41/64 | prefill | 53.558 | 53.674 | 1.0022 | 0.9872–1.0174 | 0.9920 | parity |
| Mia | 41/64 | decode | 22.184 | 24.061 | 1.0846 | 1.0629–1.1067 | 1.0698 | faster |
| Mia | 41/64 | wall | 4.962 | 5.118 | 1.0315 | 0.9758–1.0904 | 0.9933 | parity |
| Mia | 1131/128 | prefill | 487.544 | 488.434 | 1.0018 | 0.9985–1.0051 | 0.9996 | parity |
| Mia | 1131/128 | decode | 21.181 | 22.656 | 1.0696 | 1.0677–1.0715 | 1.0683 | faster |
| Mia | 1131/128 | wall | 7.288 | 7.512 | 1.0307 | 0.9956–1.0671 | 1.0068 | parity |

<details>
<summary>Primary throughput samples in ABBA order, tok/s</summary>

| Cell | Block 1 | Block 2 | Block 3 |
| --- | --- | --- | --- |
| TFQ6 41/64 prefill | 75.101 / 78.689 / 79.252 / 79.284 | 79.571 / 79.417 / 79.436 / 78.959 | 78.914 / 79.474 / 78.642 / 79.259 |
| TFQ6 41/64 decode | 17.508 / 18.487 / 18.523 / 17.394 | 17.380 / 18.524 / 18.479 / 17.382 | 17.367 / 18.504 / 18.455 / 17.377 |
| TFQ6 41/64 wall | 6.040 / 6.187 / 6.175 / 6.045 | 6.048 / 6.169 / 6.174 / 6.032 | 6.024 / 6.179 / 6.155 / 6.018 |
| TFQ6 1131/128 prefill | 326.504 / 325.534 / 326.154 / 325.222 | 326.777 / 324.805 / 325.726 / 324.913 | 327.022 / 326.171 / 325.803 / 320.215 |
| TFQ6 1131/128 decode | 17.072 / 18.010 / 18.041 / 17.031 | 17.014 / 17.949 / 18.009 / 16.958 | 16.952 / 17.935 / 17.983 / 16.717 |
| TFQ6 1131/128 wall | 7.374 / 7.530 / 7.553 / 7.356 | 7.365 / 7.533 / 7.532 / 7.336 | 7.357 / 7.526 / 7.539 / 6.945 |
| Mia 41/64 prefill | 53.215 / 53.854 / 53.428 / 53.646 | 53.707 / 53.659 / 53.372 / 53.814 | 53.492 / 53.715 / 54.022 / 53.477 |
| Mia 41/64 decode | 21.605 / 24.047 / 24.044 / 22.329 | 22.307 / 24.059 / 24.024 / 22.278 | 22.317 / 24.099 / 24.094 / 22.280 |
| Mia 41/64 wall | 4.632 / 5.118 / 5.098 / 5.028 | 5.023 / 5.120 / 5.111 / 5.040 | 5.036 / 5.130 / 5.132 / 5.025 |
| Mia 1131/128 prefill | 486.488 / 486.984 / 488.317 / 488.226 | 488.067 / 490.404 / 488.203 / 487.369 | 487.392 / 488.521 / 488.178 / 487.721 |
| Mia 1131/128 decode | 21.129 / 22.675 / 22.627 / 21.242 | 21.216 / 22.691 / 22.658 / 21.147 | 21.174 / 22.681 / 22.602 / 21.180 |
| Mia 1131/128 wall | 7.016 / 7.512 / 7.520 / 7.338 | 7.354 / 7.519 / 7.504 / 7.339 | 7.352 / 7.505 / 7.513 / 7.336 |

</details>

Mia passed the gate against `7269fef7e` in plain mode. Short generations
were identical. The long prompt yielded six distinct token sequences,
with four in A and three in B. Prefill logits varied within both arms.
TFQ6 passed both decode cells and long prefill. Short prefill remained
unresolved after three blocks, motivating two additional short blocks.

TFQ6 greedy equality failed. The two arms had identical prompt IDs and
prefill top logits for each prompt. All six primary runs per arm repeated
the same sequence, but the sequences first differed at generated tokens
22 and 77 (one-based). The E7 warp split scales partial sums separately.
The original kernel combines integer contributions before each FP32 FMA.
On the workstation a diagnostic preserving the original summation order
matched 10,240 of 10,240 output floats across two disjoint top-6 groups
at width 5120 and hidden size 2304, covering all 12 rates. Four ordered
variants passed the mixed-rate Spark fixture. They measured 144.51–151.94
GB/s in `e7follow`, below the retained operator's 169.50 GB/s.

Job `e7diag` relinked the candidate with just the ordered `pack` projection
object, which combines the four subgroups' integer sums by warp shuffles.
Both prompts and **all 64 and 128 generated IDs** then matched A. Single
observations were 18.483 and 18.012 tok/s. This isolates the summation
order as the cause. The ordered projection is a diagnostic only. Its two
operator runs measured 151.84 and 151.94 GB/s. It has no interleaved
full-model comparison. B retained the faster isolated operator. The diagnostic source remains
on spark at `~/e7-receipts/pack.cu`.

### Nsight Systems

Job `e7capture` profiled 41/32 plain-mode turns on both arms with
`nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none`.
Job `e7export` retained the four SQLite databases on spark in
`~/e7-receipts/`. The TFQ6 chunk was 1024 and the Mia chunk 512 to leave
room for profiling. For each database, pair the 1,240 decode RouteKernel
events with the three associated MoE kernels in start order (31 decode
steps × 40 layers). Exclude the 40 prefill reductions for TFQ6 A.
Microseconds are means per layer. Span runs from the first kernel's start
through the last kernel's end, including gaps and counting overlap once.
Effective GB/s divides the uniform routing bytes above by the total span
per token. Actual per-token expert bytes were not instrumented.

| Database | First µs | Second µs | Third µs | Span µs | ms/token | GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `trace-tfq100A.sqlite` | Gate/up 173.023 | Down 98.827 | Reduce 1.679 | 273.610 | 10.944 | 98.08 |
| `trace-tfq100B.sqlite` | Prep 7.786 | Gate/up 109.978 | Down 71.673 | 189.015 | 7.561 | 141.97 |
| `trace-miaA.sqlite` | Rotation 5.410 | A 173.748 | B 141.605 | 317.062 | 12.682 | 130.59 |
| `trace-miaB.sqlite` | Rotation 5.607 | A 150.872 | B 84.941 | 237.822 | 9.513 | 174.10 |

On the PDL-capable device, TFQ6 B prep and gate/up overlapped in all
1,240 pairs, and gate/up and down in 923. Mean signed overlaps were
0.252 and 0.170 µs. Both Mia B pairs overlapped in all 1,240 instances
by 0.377 and 3.221 µs on average. These timestamps establish overlapping
kernel lifetimes. They do not measure simultaneous instruction issue.
TFQ6 prep exceeded the proposed 2.5 µs target.

Mia's 1,240 graph memsets of 3,616 bytes disappeared. The CUDA runtime
table recorded 41 `cudaMemsetAsync` calls in A and one in B, with no
MoE counter memset in B. The average delay between route completion and
rotation start changed from 9.577 µs to a 0.266 µs overlap. No positive
gap remained. Both arms launched 1,240 L2 prefetch kernels, averaging
15.260 and 12.363 µs respectively. Every corresponding prefetch had
finished more than 314 µs before route completion in **both** traces.
The baseline does not reproduce a route-window prefetch stall. These
captures cannot attribute the vanished gap to the single-step budget or
prove elimination of all join stalls.

### Extended short TFQ6 screen and default-mode checks

Job `e7follow` appended two complete ABBA blocks after the initial
inconclusive short prefill result. The following five-block analysis
includes every primary sample. This extension was decided after reviewing
the original three blocks. The same 1% bound was used throughout.

| 41/64 phase | Block 4 ABBA | Block 5 ABBA | A | B | Ratio | Two-sided CI | Lower limit | Gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Prefill | 78.798 / 78.809 / 80.539 / 78.890 | 79.115 / 80.055 / 79.571 / 78.845 | 78.664 | 79.387 | 1.0092 | 0.9977–1.0208 | 1.0004 | parity |
| Decode | 17.449 / 18.560 / 18.571 / 17.491 | 17.457 / 18.564 / 18.545 / 17.463 | 17.427 | 18.521 | 1.0628 | 1.0609–1.0647 | 1.0613 | faster |
| Wall | 6.051 / 6.175 / 6.189 / 6.058 | 6.055 / 6.183 / 6.158 / 6.061 | 6.043 | 6.174 | 1.0217 | 1.0191–1.0244 | 1.0197 | faster |

The extended TFQ6 performance gate passed with five short and three long
blocks. The additional samples repeated the same cross-arm token mismatch.

The first baseline default Mia probe at chunk 1024 failed during prefill
because the plan report inventory could not be funded. Job `e7follow`
used chunk 512 on both arms with history enabled. These single observations
are a functional check only. Neither the chunk nor speculative policy is
the same as in the primary comparisons.

| Prompt/gen | A prefill | B prefill | A decode | B decode | A accepted/drafted | B accepted/drafted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 41/64 | 51.846 | 52.912 | 20.030 | 21.494 | 0/7 | 0/7 |
| 1131/128 | 431.078 | 433.433 | 20.982 | 23.166 | 6/15 | 6/24 |

### Mia GSM8K spot check

Job `e7gsm` with chunk 512 scored **19/22 (0.8636)**, above 0.818.
All 19 stopped answers matched. Examples 3, 13 and 14 (one-based)
reached 768 generated tokens and count as misses. There was no retry
or substitution. This is a candidate-only spot check on the
[OpenAI test split](https://github.com/openai/grade-school-math/blob/master/grade_school_math/data/test.jsonl).

### Initial review status

The extended change-versus-baseline performance gates passed. The operator
bandwidth estimates use a uniform top-6 selection. Full-model bandwidth
was lower than the synthetic operator screen. Exact TFQ6 greedy equality
was unresolved in B. The original default-mode
Mia probe at chunk 1024 did not complete on A. Default checks at chunk
512 passed on both arms. Neither profile supports a causal claim about
route-window L2 prefetch stalls.

`clang-format-21` on changed C++/CUDA lines, `tools/llmp_boundaries.py`
(1,235 files, zero problems), `tools/llmp_headers.py` and
`git diff --check` passed on the workstation.

## Review revision C

### Operator results

Job `e7rbench` ran three complete ACCA blocks against the same baseline
kernel sources, rebuilt with the multi-token harness. Each launch reads
six distinct experts per token without reuse between tokens. Each of the
six samples per arm below is the median of nine event intervals. Rates
are effective GB/s over the same rotation bytes as B. Ratios divide the
medians before rounding. These measure the operator at a fixed batch
size, excluding serving and scheduling.

| Operator | Tokens | A median | C median | C/A | A range | C range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EXL3 | 1 | 129.610 | 183.635 | 1.417 | 128.35–134.45 | 180.17–192.45 |
| EXL3 | 2 | 138.960 | 197.575 | 1.422 | 137.34–140.69 | 196.28–197.89 |
| EXL3 | 4 | 145.905 | 211.320 | 1.448 | 145.08–146.24 | 210.20–212.69 |
| TFQ6 | 1 | 102.560 | 167.205 | 1.630 | 101.47–104.85 | 161.71–168.81 |
| TFQ6 | 2 | 119.375 | 175.970 | 1.474 | 118.70–122.36 | 173.90–179.08 |
| TFQ6 | 4 | 136.395 | 190.415 | 1.396 | 135.87–136.82 | 187.11–191.42 |

The one-token TFQ6 result remains below 180 GB/s. The two hot TFQ6
kernels still use 80 registers with zero stack and local bytes on SM 121.
The mixed EXL3 operand check now rejects any nonzero maximum below a
supplied host rate. Unknown maxima still select the full decoder.

### TFQ6 full-model recheck

Job `e7rperf` repeated the fresh, plain 1.00 bpw protocol above with
three ACCA blocks and the same verified artifact on both arms. All 24
turns completed. The table gives geometric mean tok/s and the same 1%
parity analysis. The first A short prefill ran at 75.569 tok/s. It is
included in every analysis.

| Prompt/gen | Phase | A | C | Ratio | Two-sided CI | Lower limit | Gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 41/64 | prefill | 78.539 | 78.806 | 1.0034 | 0.9677–1.0404 | 0.9791 | unresolved |
| 41/64 | decode | 17.423 | 18.516 | 1.0627 | 1.0594–1.0661 | 1.0605 | faster |
| 41/64 | wall | 6.034 | 6.178 | 1.0239 | 1.0180–1.0298 | 1.0199 | faster |
| 1131/128 | prefill | 325.795 | 325.434 | 0.9989 | 0.9953–1.0025 | 0.9965 | parity |
| 1131/128 | decode | 17.070 | 18.044 | 1.0571 | 1.0494–1.0648 | 1.0519 | faster |
| 1131/128 | wall | 7.369 | 7.544 | 1.0238 | 1.0209–1.0267 | 1.0218 | faster |

Each arm repeated the same generated IDs on all six runs per prompt.
The arms agreed on all prompt IDs and reported prefill top logits.
Greedy generations first diverged at **42** and **77** respectively
(one-based). The parity correction leaves the FP32 reduction order
different from A.

Job `e7rexport` retained `trace-tfq100C.sqlite` from the 41/32 profile
in the same Spark receipt directory. Across 1,240 layers the mean times
were 8.187 µs for prep, 112.496 µs for gate/up and 73.241 µs for down.
The mean span was 193.500 µs or **7.740 ms/token** (138.68 GB/s under
the uniform top-6 byte estimate). All prep and gate/up pairs overlapped,
as did 894 gate/up and down pairs. Prep remains above 2.5 µs.

After the unresolved short prefill result, job `e7rqual` added three
complete short ACCA blocks before running the quality check. These
six-block results include all samples. The three long blocks remain
unchanged. The extension was decided after seeing the first three blocks.

| Prompt/gen | Phase | A | C | Ratio | Two-sided CI | Lower limit | Gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 41/64 | prefill | 78.756 | 79.030 | 1.0035 | 0.9936–1.0135 | 0.9957 | parity |
| 41/64 | decode | 17.440 | 18.521 | 1.0620 | 1.0594–1.0646 | 1.0600 | faster |
| 41/64 | wall | 6.038 | 6.167 | 1.0214 | 1.0173–1.0255 | 1.0181 | faster |

The extended analysis passes the regression gate against A. All extra
short runs repeated their respective arm's IDs. No faster-reference
qualification is implied.

### Matched TFQ6 quality

Job `e7rqual` used the same 22 GSM8K questions, prompt, scoring and
768-token limit as the Mia check. Each TFQ6 arm loaded once with chunk
1024. All 44 turns were fresh and plain with zero prefix reuse. The
prompt IDs matched on all 22 questions. Nine answers had identical
generated IDs. Both arms scored **19/22 (86.36%)** with the same three
misses. A truncated cases 3, 8 and 13. C truncated 3 and 8 and stopped
with an incorrect answer on 13. This is a matched check against numeric
ground truth on a small sample. It establishes neither full-test
equivalence nor greedy token equality.

### Functional recheck on spark

Jobs `e7rfunc`, `e7rremain`, `e7rcontrol`, `e7rggcheck` and `e7rggfinal`
ran under `--gpu-functional`. The first job hit its 600-second limit
during a fork test. The remaining five serving cases ran to completion
in `e7rremain`. Counts below include each case once. The fresh TFQ6
binary in `e7rcontrol` includes explicit finite checks on the second
replay as well. It passed all six tests. The dp4a comparison uses
1e-5 on three input cases including nonzero means and F > H. Both the
output and workspace are poisoned before replay. The mixed EXL3 tests
passed 6/6 and selection passed 36/36.

| Fixture | Passed | Failed | Blocked before scoring |
| --- | ---: | ---: | ---: |
| `component_runner_qwen2_gpu_test` | 18 | 0 | 0 |
| `component_runner_qwen2_exl3_gpu_test` | 29 | 1 | 0 |
| `qwen38_engine_serving_gpu_test` | 19 | 4 | 0 |
| `qwen38_joined_mtp_gpu_test` | 0 | 1 | 0 |
| `qwen38_joined_score_gpu_test` | 0 | 0 | 6 |
| `ggml_lower_dsv4_gpu_test` | 37 | 0 | 0 |

The unmodified baseline test sources cannot compile with the old ABI
bounds. Job `e7rfixtures` built controls using the same fixture accounting
with production sources and the source lock restored to `7269fef7e`,
then rebuilt C. All six execution failures reproduced with the same
assertions and values on the controls. The follow-up below covers those
six failures. No frozen hashes or numerical tolerances changed.

- `Exl3MatMulIdRoutedMoEMatchesReferenceAndMeasuresThroughput` failed
  the dense four-bit GEMM row comparison at row 0, column 0, batch 16.
  Both builds gave 2.73556781 versus 2.73557115 solo. Patch 0026 uses a
  different partial sum order when the upper eight rows are live.
- `PublishedGgufMatchesFrozenHeadsStateAndSpill` had eight identical
  mismatches in A and C (logits 0 and 1, heads, tokens and history 1,
  and states 0 through 2). `NativeC2ServerDefaultOptionsReopen` reported
  a missing turn checkpoint. Both GGUF and MTP
  `ConversationKeptAcrossARestartContinuesExactly` found zero checkpoints
  for owner 0 instead of one.
- `OwnedUnequalPendingRestoresAndChangedInputCapture` rejected the same
  unpaid stage 0 verify shape with one row and one owner in both builds.
- The manual score executable reported six setup failures on the missing
  scratch setting. Its [historical recipe](../m36-numerical-audit/qwen-quantized-reference.md)
  requires a fresh directory per case and an external 4,080-byte
  `LLMP_QWEN50_IDS` file with SHA-256
  `3cd946c3876501eccbe079b9d2700e542e66242be241a8549546df8d9b23e468`.
  The authenticated file was absent. No substitute was used.

The first GGML run passed 33/37. The descriptor charge needed rounding to
whole 2 MiB catalog extents and selected-source state required 114,338,304
bytes. The fixtures now account for cuBLAS, pool, activation or packed
storage and persistent state inside the original 192 MiB device budget.
The mapped fixture uses 32 MiB packed storage with a separate bounded
state range. The earlier run in `e7rggcheck` finished before the rebuild
linked. The complete rebuilt binary passed 37/37 in `e7rggfinal`.

After restoring C, `e7rsources2` passed all 24 matches of
`ctest -R sources`, including the five source-labelled tests. The final
workstation header audit and boundary check passed (1,235 files, zero
boundary problems).

Post-review test-harness fix (`main-e7-verify2` on `spark`): replaced
null-stream `dy.Zero()` / `cudaMemset(ctr)` in
`tests/unit/exl3_mixed_mul1_gpu_test.cc` with `cudaMemsetAsync` on the
non-blocking launch stream (plus `cudaDeviceSynchronize()` after host-to-device
copies) to eliminate a pre-existing stream-ordering race exposed at
`tokens=16`. On the merged tree, `exl3_mixed_mul1_gpu_test --gtest_repeat=30`
passed 30/30 iterations (180/180 tests), `tfq6_gpu_test` passed 6/6,
`exl3_selected_test` passed 36/36, and `sources.{lock,receipt,gemma_moe,focused_closure}`
passed.

### Follow-up on the six GPU failures (2026-12-23, spark)

- ExLlamaV3 patch 0040 reduces both halves of the 16-row slot in the
  same reverse split-K order, preserving intermediate FP16 rounding.
  The exact comparison now also crosses the eight-row boundary at nine.
- Both sides of the GGML update (`013c9375f` and `b7d2948e0`) reproduced
  the frozen GGUF results. The first divergence was before spill.
  `03baca17c` applied Engram's positive sign at zero to Qwen PLE,
  changing its gate and preventing two `llmp.ple.mix` matches per
  program. Restoring Qwen's `sgn` as in llama.cpp's `qwen4exp.cpp`
  recovered all eleven digests unchanged. Engram keeps its own rule.
- The three restart cases now follow the persisted whole-branch entry
  through cold adoption (D-105). With no pressure there is no intermediate
  turn checkpoint. This exposed two bugs. A short drafter region needed
  a whole block for its snapshot pack, and the feature drafter needed
  its anchor cells, cursor and feature spans preserved independently.
  Otherwise catch-up could skip a row whose feature had rolled out.
- BP-22 drains owner 1's excess two draft rows without a head before
  joining both owners for two rows each. Missing the drain caused the
  one-row verify fallback. The fixture funds both draft shapes and
  checks both captures replay with changed inputs.

On `spark`, `fix6full` passed all 23 serving cases. `fix6finaltests`
passed all 30 EXL3 and the joined MTP case, all 24 `ctest -R sources`
matches, 141 lifecycle, spill and retention cases and seven targeted
component, planner and fused-kernel cases. The independent depth-2k check
(`fix6ref`, `fix6qfinal`) used unsloth/Qwen3.8-Flash-Next-GGUF
`38bb39ee` UD-IQ3_XXS, llama.cpp b13043 (`6606b17d`, 512 rows) and
a 2,048-row native chunk. Across 2,047 targets the perplexity delta
was −1.1963%, mean absolute ΔNLL 0.17930 and hard mismatches 84, within
the [existing bounds](../m35-d3b-ggml-mmq/qgate/bounds-qwen38-gguf-depth2k.json).

Post-review verification on the final merged binary (`main-fix6-verify` and
`main-fix6-verify2` on `spark`, after adding `entry_spill.cc` corrupt-stage
count/lag validation and updating the stale `llm.cc` comment): all 226 tests
passed with 0 failures (`components_qwen38_test` 53/53, `slot_lifecycle_test`
84/84, `retention_serving_test` 35/35, `component_runner_qwen2_exl3_gpu_test`
30/30, `qwen38_engine_serving_gpu_test` 23/23, `qwen38_joined_mtp_gpu_test`
1/1). Note: `dsv4_engine_serving_gpu_test` restart checks were not run (their
artifacts `a7d4b845…` / `ece99a8e…` are not staged in `spark`'s store), and
the `!c_fp32` (`kF16`) output leg of EXL3 patch `0040` was verified by code
inspection.
