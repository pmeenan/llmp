<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# F32 HC norm and fold capability spike

This bounded U7a slice removes the F32 HC norm/fold's minimum width and
stream limit. Norm accepts positive storage-bounded stream counts; the fold
uses the IR parameter's U32 stream count and the same byte bounds. Generic short rows use the pinned GGML RMS reduction's 256
threads; wide rows use 1,024. The fold processes streams in chunks of eight
with ordered F32 output accumulation, applying the stream reciprocal only
once. Complete byte products bound admission; generic grids and indices are
independent of logical stream counts. The existing schedule remains selected
where its signed column increments and physical grids fit. HC preparation,
Sinkhorn, family naming and the other U7a work remain open.

## Prospective screen, 2026-10-30

Before candidate timing: run three A/B/A triplets for `norm 1`, `norm 33`,
`norm_bf16 1`, `norm_mix 1` and `norm_mix 33` in one exclusive supervised
`spark-b` job (assigned after the main model regression batch completed). Each is width 2560 / streams 4. The acceptance ceiling is 1.10
candidate / mean baseline bookends, with baseline movement at most 10%.
Report any failed triplet without retrying or pooling changed candidates.
The unchanged current-shape CUDA body is retained; this screen verifies the
compiled dispatch and regression cost rather than assuming it is neutral.

The extended `llmp_hc_reduce_bench` collector is built identically against
baseline `d3277d79` and candidate. It validates finite constant inputs against
their formulas, captures 128 kernel nodes, checks that replay overwrites a
poisoned output, and times 128 replays with CUDA events after four warmups and
for seven samples. Each process reports a median; output hashes must match
across every arm and triplet. Metadata, allocations and bound checks are
outside the timer. No whole-model performance or quality claim follows.

New shapes are compared with the ordinary GGML decomposition and FP64 math,
including short/unaligned widths, 9/17 streams, zero and nondefault finite
epsilon, BF16 rounding, physical-grid tails and admission/storage refusals.
The main integration run checks the affected Qwen/DeepSeek model areas once
on merged sources. Raw output remains outside the repository.

The completed screen and its limits are recorded in [RESULTS.md](RESULTS.md).

Main's merged adoption checks pass on both native Spark builds, all 4,038
shared checks and the 85 affected model checks, without failures or skips.
See [the final scope and provenance](RESULTS.md).
