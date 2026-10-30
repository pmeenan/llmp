<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# BF16 HC preparation capability spike

This bounded U7a spike addresses BF16 HC preparation only. Sinkhorn HC and
all other outstanding U7a kernels remain open. The existing vector and cluster
kernel bodies and launch dimensions are retained. A named scalar implementation
covers positive widths and stream counts outside the vector schedule's actual
float4, register-array and CTA limits, subject to checked signed byte products.

The scalar implementation normalizes one stream row per 256-thread CTA, with
wide grid-stride indices and a bounded physical grid. Optional residual combine
writes the normal output streams. Injection reconstructs the unrounded F32
normalized values using one saved inverse RMS per stream row, never the rounded
BF16 output. These scales are appended to the generic preparation's output blob;
the existing physical-root estimator charges that exact layout, and its normal
completion-aware activation lifetime owns the temporary. No hidden allocation
or separately managed workspace is introduced.

For waves with one selected output per owner, the preparation rewrite queries
an explicitly row-invariant BF16 companion product for both low-rank products.
The shared capability uses the native vector kernel's actual K/column limits
and an unchanged whole-weight leaf. Unsupported pairs retain the complete
primitive graph before fusion, including width 8192/four-stream and width
4096/eight-stream cases. Native lowering independently authenticates the
selected-owner corridor and rejects forged protected plans. Known weight views
are refused by the companion capability, matching the native leaf check.

## Prospective protocol, 2026-10-30

Before candidate timing, retain the qualified kernel source hash and build the
same extended `llmp_hc_reduce_bench` against both source arms. Baseline is
`7e34a9e3` plus the integrated wave-4 EXL3 3inst, HC norm/fold and MXFP8
layout candidate (`wave4-integrated-layout-first.patch`); candidate adds only
this preparation spike. Both arms use the same integrated source baseline. Record source/module/executable identities, host,
GPU, driver and CUDA runtime. Use one exclusive supervised Spark job.

Run three A/B/A triplets for each width-2560/four-stream legacy case:
`prep_both 1`, `prep_combine 8`, `prep_both 37`, `prep_inject 9`, `prep 5`.
Use the median of each process's seven measured samples. Acceptance requires
every candidate/mean-bookends ratio at most 1.10 and
`abs(A2-A1)/mean(A1,A2)` at most 10%. All logical output hashes must match
across arms. Retain every failed triplet; do not retry or pool a changed
candidate. Each process checks finite constant inputs against their formulas,
captures 128 kernel nodes, proves replay overwrites poisoned logical outputs,
then measures 128 replays after four warmups and for seven samples. Metadata,
allocation, checks and padding bytes are outside the timer/output hash.

Parameterize the existing independent FP64 comparison across the five legacy
forms, widths 1/4/31/33/255/257/4097/8192, streams 1/3/9/17, all optional
combine/inject combinations and finite epsilon 0/nondefault. Preserve existing
NMSE ceilings: combined streams 1e-12, BF16 normalized output 2e-5, inject
logits 1e-9. Require finite outputs and intact surrounding canaries; execute
past 65,535 logical rows. Capability and native controls cover packed strides,
known alignment, missing/wrong optional inputs, wrong output shapes, aliasing,
nonfinite epsilon and checked signed-storage overflow. Large metadata-only
cases cover dimensions beyond I32 without attempting resource allocation.
Planner/lowering checks exercise scalar preparation with an admissible
companion pair (width 128/nine streams), exact funded storage and output views,
whole-weight reshape refusal, and preserved primitive fallback for unsupported
protected pairs under both all-decode and multirow owner groups.

Builders run a native build of touched targets and focused HC tests on their
assigned Spark. The integration owner runs the shared set and affected Qwen
model area once on merged sources. New shapes receive correctness evidence;
this protocol makes no new-shape throughput or whole-model speed claim.

The retained legacy preparation/cluster source region's SHA-256 is
`8e8864ad48aa55f1492f68cea049fa269e694fda055413ff82101a4a072705c2`;
its source is byte-identical before any measurement. Native targeted checks
and all 15 legacy timing triplets passed; the independent review's selected-owner
fallback and weight-view findings were fixed. See [RESULTS.md](RESULTS.md) for
failures, evidence and provenance. The integration owner still runs merged
shared/model checks before landing.

Main's merged checks pass: both native Spark builds, 4,043 unique shared
checks, 37 Qwen3.8 model checks, 126 rebuilt CPU planner checks and the source
format/license/portability gates. See [final evidence](RESULTS.md).
