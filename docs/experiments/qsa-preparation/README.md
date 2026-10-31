<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Shared QSA preparation and pooling: prospective U7a slice

Status: the pre-review candidate passed native focused checks and all 18
registered legacy triplets; see [results](RESULTS.md). Review found a pool-weight
layout hole and wide RMS accumulation error. Repairs pass a fresh native build
and 13 focused identities; independent repair review and final merged checks
pass. The baseline is `34f1fe9d` plus the identical collector below.
The final candidate source and executable identities must accompany results.
This qualifies shared operators only, not new model combinations or throughput.

## Contract

The named `llmp.qsa.prep.streaming` and `llmp.qsa.pool.streaming` recipes use
streaming warp reductions and reread input values, with no temporary allocation.
Widths, head counts, rows and pooling ratios follow checked I32 indexing and
signed byte-span bounds instead of model dimensions or head-sized arrays.
Means retain cell addition order. A pool writes only the blocks completed by
the owner's chunk, starting at `first_position / ratio`; it reads earlier raw
cells in that first block, preserves incomplete and previously completed blocks,
and rotates each new key at its block's first position before BF16 conversion.

Both recipes implement forward IMROPE with replicated text positions, positive
even rotation dimensions within the head, even offset, finite positive frequency
and amplitude scaling and finite nonnegative epsilon. Rotation tables, inverse,
YaRN and Llama3 are not claimed. The IR disallows proportional multi-section
rotation. Replicated position planes make the section choice immaterial; the
lowerer still authenticates typed positions, block cells, the latest raw-cache
store, and the writable state owner. The qualified legacy kernel bodies,
launches and selection priority remain intact.

Every supported scalar is copied into a checked 32-byte custom parameter
payload after GGML's header. Generic physical checks require current views
contained by every parent, disjoint outputs and checked spans. The pool's
existing ordering-marker tail remains funded by the positions' root; the new
kernels need no scratch and use the same completion and capture ownership.

## Prospective correctness checks

Build only `ggml_lower_qwen38_test`, `qwen38_fast_test` and
`llmp_qsa_preparation_bench` on the assigned Spark. The new `QsaStreaming*`
controls exercise the actual named selected planner/lowerer/bound GPU plans at
widths 18/66/513/1058, rotation dimensions 16/34/128/1024, nonzero offsets,
frequency/amplitude scales and pooling ratios 1/33/37/65. The scalar oracle
uses FP64 reduction and rotation; retain the existing prep NMSE <= 1e-6 and
BF16 pool NMSE <= 1e-5 bounds. Unwritten pooled rows remain exactly poisoned.
Changed-input replay uses the same capture twice after new input uploads and
output poisoning, with positive completion before destruction.

Controls also cover exact and one-byte-short activation funding, incorrect
position declarations and borrowed state, overflowed extents/strides,
output/input aliases and stale/short parent views. Run existing `Qsa*` focused
controls, including qualified prep/pool/indexer/attention and staging ownership.
The full shared suite and affected Qwen3.8 model union run on the final merged
tree under the orchestrator's existing batch, once before commit.

## Review repair and prospective regression

The generic shared RMS helper now squares, accumulates and reduces in FP64,
divides by the exact integer width and computes reciprocal square root in
FP64, then rounds the normalization factor once to F32. A finite F32 square
is exact in FP64, and even `INT32_MAX` maximum finite F32 squares cannot overflow
FP64. At most 2^26 additions per lane bound positive-sum relative accumulation
error below 7.5e-9, including the five warp additions. This is an accumulation
bound, not a guarantee of finite outputs: the F32 factor, output arithmetic,
FTZ and nonfinite behavior retain their range limits. Pooling means retain the
primitive's ordered F32 addition, including possible overflow. The wider
arithmetic needs no scratch and adds constant registers and FP64 work only to
the generic recipes; no new-shape throughput claim follows.

`QsaStreamingWideRmsUsesAnalyticOracleAndPoisonedReplay` selects and lowers the
real streaming recipe at width 2^21, one head/row, position zero, unit weights,
epsilon 1e-6 and rotation span 64. Its three F32 arrays total 24 MiB. The first
32 inputs are 4096 and the remaining inputs are one: the exact analytic square
sum is 538968032. The pre-repair lane accumulation loses the tail, producing
536870912 and NMSE 3.807148721e-6. The unchanged 1e-6 limit rejects that result.
The same capture replays with the tail changed to two, and then uniform finite
1e20 inputs whose squares overflow F32 but whose normalization factor is normal.
Each execution starts with poisoned output and uses a closed-form analytic
oracle, independent of either reduction. Existing small/irregular prep and pool
cases retain their 1e-6/1e-5 limits. The physical regression now includes pool
weights with zero/padded strides, a contained current view and a parent one byte
short; only contiguous, contained weights pass.

The repaired candidate passed a fresh three-target native build and inventory-
selected focused run (13 CTest identities, including the new wide identity). Legacy kernel definitions and launch callbacks compare byte-identical
to `34f1fe9d`; the retained 18-triplet legacy screen remains applicable to those
unchanged bodies, rather than measuring the new generic reduction.

## Prospective legacy regression screen

The identical `qsa_preparation_bench.cc` collector is compiled in both arms.
Arguments are `pool width heads rows ratio`, where pool is 0 for prep and 1
for pool. The fixed cases are:

| Operation | width | heads | rows | ratio |
| --- | ---: | ---: | ---: | ---: |
| prep | 128 | 4 | 1 | 16 |
| prep | 256 | 24 | 17 | 16 |
| prep | 512 | 3 | 512 | 16 |
| pool | 128 | 1 | 1 | 16 |
| pool | 128 | 1 | 17 | 16 |
| pool | 256 | 1 | 512 | 32 |

Collect three baseline/candidate/baseline triplets per case on the same
exclusive Spark. Each process captures 64 launches, replays 64 times per
sample, warms four samples and records seven. The collector checks a separate
uniform-input scalar oracle, poisoned replay, exact direct/replay/timed outputs,
positive completion, output digest and device/driver/runtime/registry/fixture
identity. Jobs are supervised with `--gpu --timeout 600`; stop on validation
failure. Raw logs stay outside Git; aggregate every triplet and failure.

For each triplet use the baseline process medians A_before and A_after and
candidate median B; A_mean = (A_before + A_after) / 2. Every one of the 18
triplets must satisfy B / A_mean <= 1.10 and
abs(A_after - A_before) / A_mean <= 0.10. These coarse bounds match the earlier
U7a operator screens and are fixed before any measurement. Do not relax bounds
or hide a failed triplet in a median; investigate failures. Matching output
hashes are required across arms. No new-shape speed, whole-model speed or
attention-head-size qualification follows.
