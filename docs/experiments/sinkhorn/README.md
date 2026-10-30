<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Standalone Sinkhorn matrix: prospective U7a spike

The candidate adds a generic implementation of primitive `hc_mix` for packed
F32 Sinkhorn matrices. Positive U32 streams and iterations, checked signed
byte extents, the input's actual mixing span, and its scale span govern
admission. The existing four-stream helper remains preferred with its
unchanged kernel and launch. Its former 100-iteration admission ceiling
becomes the actual signed-I32 parameter limit. Larger iteration counts use
the generic implementation without signed narrowing.

**Status:** native focused checks and all nine registered legacy regression
triplets pass on Spark B; see [results and provenance](RESULTS.md). The protocol
below was fixed before execution. This is one operator spike, not full Sinkhorn
HC preparation or whole-model speed qualification.

## Implementation and ownership

`llmp.hc.sinkhorn` writes the ordinary packed `[destination, source, token]`
output. A CTA owns a token matrix; threads own disjoint complete columns or
rows in each phase, with block barriers before the next axis reads them.
Initial stable softmax is over destinations, followed by source normalization
and then alternating destination/source normalization. Each normalization
starts its sum with epsilon. Intermediate values occupy only the already
funded output. No extra allocation, shared-memory matrix, stream-sized local
array, host wait or independent lifetime is introduced.

Every dimension, token stride and source-column increment in the generic
kernel is U64; its iteration counter is also widened before incrementing.
The physical grid has at most 65,535 CTAs and loops over all logical tokens.
This is a launch schedule, not a logical row restriction.

The selected implementation determines lowering. Known unsupported physical
descriptors keep the primitive decomposition. Native validation separately
checks the live shape, current view containment, canonical strides, aligned
addresses, address overflow and output/input disjointness. As elsewhere in
the GGML layer, graph tensors carry no allocator buffer: final placement and
binding fund their complete roots, and their owners retain them through
completion and graph replay. A short activation allocation must fail lowering.

## Prospective correctness checks

Build only `ggml_lower_dsv4_test`, `ggml_lower_dsv4_gpu_test`, and
`llmp_sinkhorn_bench` initially. Use the installed Spark job supervisor and
the pinned SDK CTest. No workstation compilation or GPU execution.

The focused tests are:

- `GgmlLowerDsv4Test.GenericSinkhornChecksFullParametersDescriptorsAndContainedViews`
- `GgmlLowerDsv4Test.GenericSinkhornSelectionFundsExactlyItsOutputAndRefusesShortStorage`
- Existing `SinkhornHcMixKeepsUnsupportedFormsOnTheirPrimitiveFallback` and
  `SinkhornHcMixAdmissionAndBoundLaunchKeepTheirOwnGuards`
- `GgmlLowerDsv4Gpu.GenericSinkhornMatchesReferenceDecompositionAndJoinedReplay`
- `GgmlLowerDsv4Gpu.GenericSinkhornGridStrideWritesEveryRowWithinItsFundedOutput`
- Existing `GgmlLowerDsv4Gpu.SinkhornPrimitiveMatchesNativeHelperAndChangedInputCapture`

The generic numerical table covers streams 1/2/3/4/5/8/17/33/65/257, rows
1/3/9, iterations 1/2/5/20/101/1025, packed and matrix-only inputs, explicit
mix/scale offsets, and zero, negative zero and nondefault finite epsilon.
Every finite table row compares against both the existing FP64 reference executor
and the portable primitive decomposition with **absolute error <= 1e-6**.
Changed input values exercise reuse of the same captured addresses. Unequal
owner rows consume the result downstream. A separate 65,537-row case checks
physical-grid traversal and both output canaries.

The separate `GenericSinkhornNonfiniteClassificationFollowsPortableSoftmax`
control compares NaN, +Inf, all -Inf and all-NaN columns against the portable
CUDA path at three and four streams, with changed-input replay. The generic
softmax returns zero before adding epsilon when its maximum is nonfinite or
its exponential sum is nonpositive/NaN, matching the pinned CUDA softmax.
The legacy four-stream helper retains its historical NaN propagation,
explicitly checked separately. FP64 `Executor::SoftmaxRow` zeroes columns
with a nonfinite maximum and is **not** the equality oracle for these
nonfinite cases; its equality role is restricted to finite, non-overflowing
inputs. No legacy kernel/launcher arithmetic changes.

Descriptor-only tests exercise U32 iteration extremes, invalid/overflowed
byte products and offsets, absent descriptor facts, noncanonical strides,
misalignment, wrapped addresses, aliases, stale views, short view parents,
exact output funding and a one-byte-short activation region. Extreme
iteration values are inspected and lowered, never executed. The legacy
four-stream comparisons retain their existing bitwise/nonfinite checks.

## Prospective regression screen

Use the identical `benchmarks/sinkhorn_bench.cc` collector in both arms. It
calls the original four-stream native helper at 20 iterations and epsilon
1e-6. Its symmetric finite input has a known result within 1e-6 of 0.25.
A direct launch establishes the exact output hash; poisoned capture replay
and every timed batch must reproduce it. Each process captures 128 kernel
nodes, replays the graph 128 times per sample, performs four warmups and
reports seven timed samples, device/driver/runtime, registry digest and
paid fixture bytes. Provider fences prove retirement before releasing owners.

First screen rows=1 as A/B/A. If valid and passing, finish **three triplets
for each of rows 1, 9 and 512** (nine triplets, 27 processes total). The first
triplet counts; it is not discarded. Each triplet runs on one idle Spark
under an exclusive job, with baseline A, candidate B, then baseline A again.
Builds never overlap timing on that host.

For each process use the median of its seven samples. For each triplet:

- `B / mean(A1, A2) <= 1.10`.
- `abs(A2 - A1) / mean(A1, A2) <= 0.10`.
- All output hashes agree across both arms and all triplets for that case.

An invalid bookend, failed completion, output mismatch or slow candidate is
retained and investigated, not silently retried. No new-shape throughput,
whole-model quality/latency or memory-pressure claim follows from this
legacy operator regression screen. Main performs the merged shared suite
and affected Dsv4 model checks once before adoption.

## Source provenance and unchanged legacy regions

Base: `2d3a3817`, plus the integrated HC-preparation/MX-layout baseline patch
SHA-256 `e8f7407486146ae80d1c420e4a8719e492f2915d5ab93c176bf35ee42dd9e9ff`.
The baseline Git tree recorded before these edits is
`95537c385033e9e5fff7d7608f3e97724100f947`. The MX layout is unadopted and
this operator screen does not qualify it.

The generic arithmetic derives from the already pinned MIT GGML
`ggml-cuda/dsv4-hc.cu`; its source keeps GGML attribution alongside the
llmpalooza changes. No dependency pin or third-party patch changes.
Prepared GGML tree:
`77e2273cefc7338244f3d30e519dd340b09ac999f3e758cecd8309c7e9838ada`.
The original file's SHA-256 is
`91336e95d1b370c010a1dbdee7ee4ed87e865138efe9a30e0a9d6686a6af4230`.
The original helper region from `dsv4_hc_comb_norm_cols` through the end of
`dsv4_hc_comb_f32` (stopping before `template <bool gated>`) hashes to
`3f82ad232cdc908f8850b1a7034df9fad2ad5b90853e5e97b0741ff6b07179b6`.
The unchanged `ggml_cuda_op_dsv4_hc_comb` launcher, stopping before
`ggml_cuda_op_dsv4_hc_pre`, hashes to
`a85dc7b410f2d28cc8b54e9bcfb2d951b42f55d14031f37a11b24f551be8928e`.

The identical-arm collector SHA-256 is
`40e911f355dbce20f43d55817cab10ad4491a55b27fd888d2ed3b40fbd4f749a`.
Record executables, module/registry identities, host stack and positive job
completion receipts when the screen runs; keep raw logs outside Git.

## Explicit remaining work

Full `sinkhorn_hc_pre` still requires width <= 8,192 and divisible by 256,
four-stream partial reduction and shuffle matrix, 32-float pitched carry
layout, fixed carry views and corresponding physical funding. Its fused IR
decomposition still bounds streams at 64 and iterations at 1,024; the HC
component schema still bounds iterations at 1,024. Four-stream weighted-pre
and post helper specialization also remains. None of these are closed by
this standalone primitive spike.
