<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Full Sinkhorn HC preparation: prospective U7a spike

**Status: native focused checks and all 27 registered triplets pass on Spark B;**
see [results and provenance](RESULTS.md). The protocol below was frozen before
those runs. The baseline is `ed1fad07` plus the
standalone Sinkhorn matrix spike; the candidate changes the complete
`SinkhornHcPre` recipe, including its mixing product, reduction, weighted
normalization and carry storage. No whole-model or new-shape speed claim follows.

## Physical contract and schedules

Positive width, stream and row counts, positive U32 iterations, finite
nonnegative epsilons and checked signed byte extents govern admission.
The component iteration schema uses the IR's U32 parameter range. Native
checks separately verify complete shapes, F32/F16/BF16 weight encoding,
canonical strides, aligned and nonwrapping addresses, contained/current
views and output/input disjointness. Lowering funds every output and
intermediate before binding. There is no allocation in either launcher.

Previously accepted four-stream shapes retain the original mixing and
preparation kernel bodies and launch geometry. Their output layout remains
normalized rows followed by each token's 32-float tail. Other shapes use a
256-thread mixing reduction with one partial per product and sum of squares,
then a 256-thread preparation CTA per token. Each physical grid has at most
65,535 CTAs and loops over logical work; this does not limit logical rows.
The generic preparation can also consume the legacy mix's 64 partials.

Generic tails contain post[streams], comb[streams²] and pre[streams]
scratch. Normalized rows temporarily hold the weighted values. Fixed shared
storage contains eight warp totals; no width-sized or stream-sized local
array exists. The root charges normalized rows, tails and aligned mixing
partials. Externally retained carries and independent consumers receive
separately funded packed copies, preserving their ownership and lifetime.

## Frozen correctness criteria

Build the touched targets only: `ggml_lower_dsv4_test`,
`ggml_lower_dsv4_gpu_test`, `components_dsv4_test`, and
`llmp_hc_full_preparation_bench`. Run targeted tests with the installed
Spark job supervisor (`--shared`, timeout 600). No local compilation or GPU
execution. Tests whose name contains `FullHcPreparation`,
`Dsv4HcPreAcceptsWidthsBeyondTheLegacySchedule` and
`SinkhornIterationsUseTheUnsignedPrimitiveParameterRange` are new or changed;
also run the existing HC carries/owners and Sinkhorn regressions.

The finite table compares all three outputs and owner-specific downstream
carry consumers with the independent FP64 reference executor. Widths
1/7/17/19/33/129/256/8193, streams 1/2/3/4/5/65, rows 1/3, iterations
1/2/5/20/101/1025 and all three weight encodings are represented. Both direct
execution and the same captured graph with changed inputs must meet
`abs(error) <= 2e-5 * max(1, abs(reference))`. Direct versus replay is bitwise.
The 65,537-row grid-stride case additionally checks every row against a scalar
oracle and both output canaries. Existing legacy carry/owner comparisons
remain exact against the unchanged helper recipe.

Nonfinite controls place NaN, +Inf or -Inf in all matrix bias entries at
three streams, independently of the finite pre/post values. The generic
softmax replaces a nonfinite maximum or invalid exponential sum with zero,
then adds epsilon, matching the portable softmax's established contract.
For positive epsilon, compare the resulting scalar normalization recurrence
within absolute 1e-6 and require finite normed and post outputs. With zero
epsilon, matrix division by zero produces NaN while other outputs stay
finite. The legacy kernel retains its previous nonfinite behavior.

Descriptor tests cover malformed strides, misalignment, wrapped addresses,
aliases, stale/short parents, overflowed dimensions and byte products, zero
parameters, the UINT32_MAX iteration endpoint and exact root funding with a
one-byte-short activation region. Extreme iteration counts are constructed
and lowered, never executed. The component schema rejects values above U32.

## Frozen legacy regression screen

The identical `hc_full_preparation_bench.cc` collector is built in both arms.
Its arguments are width, rows and weight encoding (0=F32, 1=F16, 2=BF16).
Screen `(width, rows) = (256,1), (4096,4), (8192,16)`, each in all three
encodings: nine cases, each with three baseline/candidate/baseline triplets
on the same exclusive Spark (`--gpu`). Each process captures 64 complete
mix/pre pairs, replays 64 times per sample, warms up four samples and records
seven samples. Bound each job at 600 seconds and stop on failed validation.

Uniform finite inputs have an independent scalar oracle for normalized,
post and matrix outputs, with absolute 2e-5 tolerance. Hash only logical
outputs, excluding unused legacy tail padding. Poisoned capture replay and
each timed batch must reproduce the direct output exactly. Retain matching
cross-arm logical-output hashes, successful completion records, device,
driver/runtime, registry digest, paid fixture bytes and every sample, sample
median and failure. For each triplet let A_before and A_after be the two
baseline process medians, B the candidate process median, and
A_mean = (A_before + A_after) / 2. Accept the legacy schedule only when
**all 27 individual triplets** satisfy both B / A_mean <= 1.10 and
abs(A_after - A_before) / A_mean <= 0.10. A median across triplets cannot
hide a failing triplet; retain every sample and failure. Do not expand or
relax either bound after observing results; investigate any failure.
No nsys or model run is needed for this initial operator screen.

This per-triplet regression and baseline-movement rule was clarified before
any full HC candidate build, test or timing run, using the same coarse
bounds as the prior HC regression screens.

Raw logs stay outside Git; write aggregate results and exact source identity
only after the supervisor reports completion. Main independently reviews,
builds and runs the final affected-check union before landing the slice.
