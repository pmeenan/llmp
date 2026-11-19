<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# XM6: lm_head and sampling (2026-11-18)

Plan entry: [XM6](../../plan.md) (cross-model slices, owner 2026-11-18).

This slice does three things:
- It measures the decode step's tail on seven models: the vocabulary product,
  its argmax, the sampler and the host copies.
- It lands the two gaps the census found, the argmax and the sampler.
- It lists the gaps that remain.

## Method

- **Census.** `run.sh` serves each model under `nsys` (CUDA API plus
  graph-node tracing) on main's refbuild (`aa317352`, the code of main
  `9a03813d`), in `spark-job --gpu` jobs `xm6-census-a` (spark) and
  `xm6-census-b` (spark-b).
- **Client.** `client.py` runs 512-token prompts, then 48 tokens at C1 and
  C4 in three modes:
  - greedy;
  - sampled: temperature 0.7, top-p 0.95, top-k 40, seeded;
  - greedy with `logprobs` 5.
- **Kernel attribution.** `kernels.py` cuts the trace into device jobs at
  each step's fence (as XM3's `census.py`). For the middle decode jobs of each
  round (about 30), it reports the last ten GPU ops in launch order with their
  median, minimum and maximum durations, plus the D2H copies.
- **Aggregates.** `summarize.py` writes [census.json](census.json).
- **Bandwidth.** Head rates are weight bytes over kernel time. The bytes come
  from the artifact's head group, or the tied embedding table. The GB10's
  measured scan rate is about 242 GB/s
  ([environment.md](../../environment.md)).

## Census (GB10, main)

| Model (head) | C | ms/step | head µs | GB/s | argmax µs | sampler µs (sampled / logprobs) |
| --- | --- | --- | --- | --- | --- | --- |
| Llama 3.2 1B Q4_K_M (Q6_K tied, 128,256) | 1 | 4.37 | 977 | 220 | 60 | 324 / 148 |
| | 4 | 5.22 | 1020 | 211 | 62 | 341 / 150 |
| gpt-oss-20b MXFP4 (Q8_0, 201,088) | 1 | 13.06 | 2463 | 250 | 100 | 450 / 200 |
| | 4 | 24.39 | 2440 | 252 | 101 | 487 / 204 |
| GLM-4.7-Flash Q8_0 (Q8_0, 154,880) | 1 | 23.05 | 1338 | 252 | 76 | 399 / 205 |
| | 4 | 48.87 | 1463 | 230 | 77 | 405 / 204 |
| Gemma 4 26B-A4B MXFP4 (Q8_0 tied, 262,144) | 1 | 17.83 | 3160 | 248 | 66 | 616 / 262 |
| | 4 | 27.38 | 3174 | 247 | 65 | 654 / 260 |
| Qwen3.8-27B Q4_K_M (Q6_K, 248,320) | 1 | 89.16 | 4911 | 212 | 126 | 539 / 244 |
| | 4 | 102.22 | 4790 | 218 | 129 | 581 / 242 |
| Qwen3.8-27B NVFP4 (NVFP4) | 1 | 87.70 | 3199 | 224 | 124 | 535 / 250 |
| | 4 | 108.16 | 3197 + 708 scale relayout | 224 | 125 | 605 / 243 |
| Qwen3.8-27B EXL3 4.0 (EXL3) | 1 | 67.56 | 4142 | 230 | 62 | 545 / 243 |
| | 4 | 70.98 | 4169 | 229 | 62 | 624 / 244 |

## Findings

1. **The head products run at bandwidth.** They reach 212-252 GB/s at one
   and four rows on every format: 88-104% of the measured scan rate.
   - The kernels are VecQ / MMVQ for Q6_K, i16 `Dot`/`MultiDot` for Q8_0,
     the decode vector kernel for NVFP4 and `exl3_gemm` for EXL3.
   - The Q6_K heads (212-220 GB/s) are the slowest: at most about 10% of a
     0.5% share of the step.
   - Split-K is not needed. Tall vocabularies give 31K-262K output blocks,
     which fill the GPU.
2. **No full-logit copy reaches the host.** A greedy step copies 4 bytes a
   row and a sampled or logprobs step one 200-byte record a row (T6a). The
   logits stay F32 on the device: 0.5-1 MB a row, written once, read by
   argmax and the sampler from L2.
3. **The argmax was latency-bound.** One block of 256 threads made one
   scalar load at a time: 60-129 µs a step, 0.1-1.4% of the step.
4. **The sampler was one block a row.** It made 12-15 passes over the row
   (maximum, logsumexp, top-k and top-p radix selects, the draw) on a single
   SM: 324-654 µs, 1-7% of a sampled step, and 148-262 µs with `logprobs`.
5. **Gemma's softcap** (scale, tanh, scale) costs 11 µs at C1 and 36 µs at
   C4. It is not fused here: below 0.15% of the step.
6. **Qwen3.8 NVFP4 at 2-4 rows relayouts every product's weight scales
   every step.** It takes the checkpoint-declared W4A4 CUTLASS GEMM (D-130),
   and `SplitScalesToAtoms` turns the artifact's split scales into CUTLASS's
   atoms per call. That is 708 µs for the head and about 6.1 ms a step over
   all layers at C4 (5.7% of the step). This is open below.

What the references run for the same step (their sources):
- llama.cpp `8019dc563`: its server samples on the host by default. It
  copies every output row's logits (`backend_sampling` is opt-in, with
  `ggml_top_k`/`argsort`/`cumsum` ops), and its greedy argmax is GGML's
  one-block `argmax_f32`. The head is the same MMVQ/MMVF product.
- vLLM: the head is a cuBLAS or quantized GEMM. The sampler (FlashInfer or
  torch sort-based top-k/top-p) runs on device F32 logits.
- ExLlamaV3: the head is its EXL3 GEMM, followed by torch-op sampling on the
  device.

## Changes

- **`llmp.argmax` (index flavours): `ArgmaxFastKernel`.**
  - It runs 1,024 threads with 16-byte vector loads on aligned rows and four
    loads in flight, then reduces with warp shuffles.
  - The answer is unchanged: `Better` is commutative and associative, and
    NaN, ±0, tie and host-greedy rules are the same.
  - The probability flavour keeps the old kernel.
- **`llmp.sample`: a row a thread-block cluster on sm_90 and later.**
  - `SampleRowsKernel<kCluster>` launches 8, 4 or 2 blocks a row: the widest
    whose blocks are all resident at once (rows × blocks ≤ SMs). sm_86, and
    launches of many rows, keep one block a row.
  - Each block walks a contiguous part of the row in ID order. Every
    reduction (maximum, finite count, logsumexp, warp prefixes, radix-select
    digit counts and masses, the draw, rank, top pairs) is combined in rank
    order through distributed shared memory at cluster barriers.
  - The token, status, rank and top pairs are the one-block kernel's for
    every key; masses are integers. Only the logsumexp's double sums change
    order, so a logprob's last bits may follow the split
    ([tokenizer.md](../../tokenizer.md#the-device-sampler-t6a)).
- **Tests** (`ggml_ops_test`).
  - The distribution test re-runs every case in launches of 1-24 rows
    (clusters of 8, 4 and 2 on the GB10) and requires word-exact records
    against the one-block run, except the logsumexp's words.
  - The scores test re-runs each row alone.
  - `SampleRowsRepeatsAtGemmaShapes` repeats Gemma-shaped rows in every
    split and requires word-exact repeats (end to end, below).
  - `ArgmaxReportsItsTime` is new.

## Operator timings

The microbenchmark is `ggml_ops_test` (captured graph, 50 launches). Main's
numbers are from T6a's report; this slice's are from job `xm6-ops-gb10b`.

GB10 sampler, temperature 0.7 and top-p 0.95:

| Logits | Rows | Main | Cluster | Speedup |
| --- | --- | --- | --- | --- |
| 129,280 | 1 | 0.34 ms | 0.113 ms | 3.0x |
| 129,280 | 8 | 0.39 ms | 0.134 ms | 2.9x |
| 248,320 | 1 | 0.69 ms | 0.161 ms | 4.3x |
| 248,320 | 8 | 0.76 ms | 0.224 ms | 3.4x |

GB10 sampler, other parameters at 248,320 logits:
- Top-k 40: 0.093 ms for one row and 0.115 ms for eight.
- Temperature 0 (the greedy record): 0.035 ms.

GB10 argmax:

| Logits | Rows 1 / 4 | Census on main |
| --- | --- | --- |
| 128,256 | 9.0 / 9.3 µs | 60 µs |
| 201,088 | 13.0 / 13.1 µs | 100 µs |
| 262,144 | 16.1 / 16.3 µs | 66 µs |

RTX 3080 Ti (sm_86):
- The one-block sampler's code is unchanged: 0.47 and 0.82 ms at
  129,280/248,320 logits, against main's 0.46 and 0.91 ms.
- Argmax: 16.5-29.8 µs.

In situ: see the end-to-end section.

## End to end

`ab.sh` alternates A (main's refbuild) and B (this slice, spark-native) in 3
pairs a model. Each run is a fresh server with the artifact's pages dropped.
`client.py --cells 1,2,4 --modes greedy,sampled --gen 64 --reps 2` drives it,
and `compare.py` gives the verdicts. Bounds: [prereg.json](prereg.json).
Aggregates: [ab.json](ab.json).

"texts within A" means A's own runs gave several texts for a request, and
each of B's texts is one of them. A sampled C4 wave's tokens follow its
composition, which arrival timing changes (tokenizer.md: "fixed at a fixed
composition").

Qwen3.8-27B, spark-b, job `xm6-ab-b` (B is the pre-review tree; the review's
fixes changed only the cluster check's per-device cache and the tests). Client
ms/step, median of 3 runs [min, max]:

| Model | Cell | A | B | B/A speed | Texts |
| --- | --- | --- | --- | --- | --- |
| Q4_K_M | C1 greedy | 88.38 [88.37, 88.50] | 88.40 [88.19, 88.61] | 1.000 | same |
| | C1 sampled | 89.07 [88.95, 89.09] | 88.66 [88.54, 88.88] | 1.005 (disjoint) | same |
| | C2 greedy | 93.56 [93.48, 93.69] | 93.68 [93.44, 93.80] | 0.999 | same |
| | C2 sampled | 94.20 [94.19, 94.39] | 93.91 [93.53, 93.99] | 1.003 (disjoint) | same |
| | C4 greedy | 101.29 [101.15, 101.33] | 101.15 [100.91, 101.46] | 1.001 | same |
| | C4 sampled | 101.93 [101.84, 102.03] | 101.59 [101.13, 101.69] | 1.003 (disjoint) | within A |
| EXL3 4.0 | C1 greedy | 67.26 [67.16, 67.36] | 67.25 [67.18, 67.25] | 1.000 | same |
| | C1 sampled | 67.97 [67.82, 68.77] | 67.39 [67.34, 67.39] | 1.009 (disjoint) | same |
| | C2 greedy | 68.91 [68.89, 69.06] | 68.94 [68.93, 69.03] | 1.000 | same |
| | C2 sampled | 69.69 [69.60, 71.26] | 69.28 [69.11, 69.32] | 1.006 (disjoint) | same |
| | C4 greedy | 73.27 [73.17, 73.35] | 73.24 [73.22, 73.27] | 1.000 | same |
| | C4 sampled | 73.90 [73.40, 73.92] | 73.25 [73.24, 73.27] | 1.009 (disjoint) | same |

In situ (B census, spark-b, against the main census above):

| Kernel | Q4_K_M | EXL3 |
| --- | --- | --- |
| Sampler, C1 / C4 | 539 → 181 µs (max 255) / 581 → 185 µs | 545 → 184 / 624 → 186 µs |
| Logprobs, C1 | 244 → 90 µs | 243 → 94 µs |
| Argmax, C1 / C4 | 126 → 19 / 129 → 23 µs | 62 → 16 / 62 → 16 µs |

The other models, 3 pairs each: Qwen3.8-27B NVFP4 on spark (job `xm6-ab`),
the rest on spark-b (`xm6-ab-c`). B/A speed; every cell is within its bound
(A's range, at most 2%) except Llama's greedy C2/C4, rerun below:

| Model | C1 g / s | C2 g / s | C4 g / s | Texts |
| --- | --- | --- | --- | --- |
| Qwen3.8-27B NVFP4 | 0.999 (disjoint, 0.1 ms) / 1.005 | 1.001 / 1.005 (disjoint) | 1.001 / 1.006 (disjoint) | same |
| gpt-oss-20b MXFP4 | 1.011 / 1.025 (disjoint) | 1.003 / 1.019 (disjoint) | 1.000 / 1.017 (disjoint) | same |
| GLM-4.7-Flash Q8_0 | 1.003 / 1.014 (disjoint) | 1.000 / 1.006 (disjoint) | 1.002 / 1.008 (disjoint) | same |
| Llama 3.2 1B Q4_K_M | 1.009 (disjoint) / 1.076 (disjoint) | 0.978 / 1.062 (disjoint) | 0.980 / 1.024 (disjoint) | same |
| Gemma 4 26B-A4B MXFP4 | 1.003 / 1.029 | 0.999 / 1.008 | 1.003 / 1.019 | C1 same; C2, C4 below |

**Repeats** (job `xm6-ab-r`, spark-b, 5 pairs; [ab-r.json](ab-r.json)):
Llama's greedy cells and Gemma's C2/C4.

| Model | Cell | A | B | B/A speed |
| --- | --- | --- | --- | --- |
| Llama 3.2 1B | C1 greedy | 4.040 [4.031, 4.053] | 3.986 [3.966, 4.004] | 1.014 (disjoint) |
| | C2 greedy | 4.983 [4.859, 5.096] | 4.988 [4.877, 5.031] | 0.999 |
| | C4 greedy | 4.548 [4.507, 4.603] | 4.488 [4.454, 4.509] | 1.013 |
| Gemma 4 26B | C2 greedy | 19.609 [19.518, 19.667] | 19.568 [19.425, 19.673] | 1.002 |
| | C2 sampled | 20.272 [20.222, 20.524] | 19.782 [19.741, 20.001] | 1.025 (disjoint) |
| | C4 greedy | 26.372 [25.987, 26.594] | 26.007 [25.929, 26.612] | 1.014 |
| | C4 sampled | 26.917 [26.552, 27.079] | 26.617 [26.576, 26.751] | 1.011 |

- **Llama's greedy C2/C4 loss does not reproduce.** The first run's 0.978
  and 0.980 were A's own spread: ms/step subtracts the `ttft` round, and
  that round is bimodal in both arms (61-63 or 69-73 ms for two 512-token
  prompts, about 0.15 ms a step after the division by 63). With 5 pairs
  every Llama cell is within its bound.
- **Gemma's texts at C2 and C4 follow arrival, in both arms.** Gemma's MoE
  products change with the wave's rows, and whether two requests prefill in
  one wave or two depends on arrival timing; most variants differ from the
  first token. Pooled over all runs (`ab` and `ab-r`: 8 an arm at C2/C4, 3
  at C1), per request:
  - C1 (one composition): one text in every run of both arms, greedy and
    sampled.
  - C2: the same set of texts in both arms (greedy 8 texts over 4 requests,
    sampled 6), none only in B and none only in A.
  - C4 greedy: 24 texts in A, 18 in B, every B text among A's. The sampler
    does not run there, and the argmax's answer is the same by construction,
    so this spread is the composition alone.
  - C4 sampled: 23 texts in each arm, 4 only in B and 4 only in A: the same
    spread, in both directions.
  Qwen3.8-27B Q4_K_M's C4 sampled is the same (12 texts in A, 10 in B, all
  among A's). No cell shows B varying where A does not.
- **The cluster sampler is reproducible at Gemma's shapes.** The test
  `SampleRowsRepeatsAtGemmaShapes` (job `xm6-det-gb10b`, GB10) runs 48
  softcapped rows of 262,144 logits (leaders crowded below the cap into
  ties) with the client's parameters, top-p alone and greedy with 5 top
  pairs. It launches them 1, 2, 3, 4, 6, 12 and 24 rows at a time (clusters
  of 8, 4 and 2) six times each. Every repeat gives the same words,
  logsumexp included, and every split gives the one-block launch's token,
  status, rank and top pairs.

**Verdict** (prereg decision tree): the operator gate passes (above), every
end-to-end cell is within its bound (Llama after its rerun), and the texts
are the same wherever the composition is fixed. Both kernels land.


## Open

- **NVFP4 at 2-4 rows: scale atoms at import.**
  - Record a `kScaleAtoms` layout for NVFP4 dense weights, as MXFP8 already
    does, and have the decode vector kernel read it. Or run the vector
    kernel at 2-4 rows instead of the W4A4 GEMM where it measures faster.
  - Bound: about 6.1 ms of a 108 ms Qwen3.8-27B C4 step. That is every NVFP4
    product, not only the head, so it is shared with XM7/format work.
- **Q6_K heads at 212-220 GB/s.** VecQ/MMVQ schedule tuning for Q6_K at
  1-4 rows. At most 0.5 ms a Qwen3.8-27B step.
- **Gemma's softcap.** Fuse scale·tanh·scale into the head's epilogue or the
  argmax/sampler read: 11-36 µs a step.
- **A sampled wave still runs the argmax beside the sampler.** The sampler's
  record already holds the greedy token at temperature 0. The cost is now
  9-16 µs.
- **Clusters of 16** (non-portable) for a single row: untried.
