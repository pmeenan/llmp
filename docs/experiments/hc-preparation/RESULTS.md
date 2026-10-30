<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# BF16 HC preparation results — 2026-10-30

The builder used Spark B (`spark-56f5`, NVIDIA GB10), the pinned
`aarch64-8486b6bf58a61039` SDK and the warm `build/spark-native` tree.
Sources were checksum-synchronized, excluding `.git`, `build` and `.env`.
The remote checkout's old Git/version label does not identify these sources:
the integrated baseline and the candidate delta/individual source hashes below
do. No build directory was copied.

## Functional checks and retained failures

The four native targets `llmp_hc_reduce_bench`, `qwen38_fast_test`,
`ggml_lower_qwen38_test` and `ggml_owner_products_test` built successfully.
The focused suite covered 66 unique tests (51 host, 15 GPU), without skips:
all owner-product and BF16-vector selection controls; the HC preparation,
norm/fold, capability, physical-root and allocation/lowering checks; the
actual selected-HC native program; and legacy fast-operation refusal/policy
controls. Initial run: 65 passed, one failed. The failed preparation test
passed after a test-helper correction and a targeted rebuild/rerun; the other
65 did not require repetition because their source and production logic were
unchanged. The integration owner still owes the merged shared suite and the
affected model tests.

Independent FP64 checks retained their prospective bounds. Worst measured
NMSE across legacy and scalar cases was `1.03383e-15` for combined streams
(bound `1e-12`), `2.98868e-6` for normalized BF16 (bound `2e-5`) and
`6.16732e-14` for injected F32 logits (bound `1e-9`). Outputs were finite,
256-byte surrounding canaries stayed intact, and 65,537 logical rows passed.
All four optional combine/inject forms passed. Exact scalar allocation checks
passed for inverse scales and every output view. The admitted nine-stream
selected-owner graph lowered with its protected vector pair; unsupported wide
pairs retained primitive fallback under both `[1,1]` and `[3,3]` owner groups.
Whole-weight reshapes and forged native view descriptors were refused.

Every failed attempt remains in the raw receipts, not hidden by the successful
runs:

- `u7a-hcprep-baseline`: collector-only build failed on a signed `region`
  loop index multiplied by a byte size; corrected to `size_t`.
- `u7a-hcprep-build`: fixed recipe-table capacity still said 160 after two
  registrations; corrected to 162.
- `u7a-hcprep-build2`: parameterizing the FP64 fixture exposed implicit
  integer-to-float conversions; corrected with explicit FP64 conversions.
- `u7a-hcprep-focused`: the old `PlannedFor` helper lowered a fixed legacy
  model for every input geometry, causing scalar recipe-name assertions to
  fail. All numerical, finite and canary checks already passed. The helper
  now actually plans and lowers the tested preparation's geometry and optional
  operands, with the same expected scalar recipe assertions.
- `u7a-hcprep-build4`: that new test helper initially referenced an internal
  layout accessor and the wrong shape namespace; corrected to read the public
  metadata and use `format::Shape`.

Successful build receipts are `u7a-hcprep-baseline2`, `u7a-hcprep-build3` and
`u7a-hcprep-build5`; the focused retry is `u7a-hcprep-focused2`.

## Matched legacy timing

The exclusive `u7a-hcprep-timing` job completed all 15 A/B/A triplets (45
processes) with no failed timing triplets. Every candidate output hash matched
both baseline bookends; every captured graph retained 128 kernels. Largest
candidate/bookends ratio was **1.04324** and largest bookend drift **1.19362%**,
within the preregistered 1.10/10% bounds. Driver was 580.178.04, CUDA driver API
13000 and runtime 13040. The host was idle before admission and free with zero
GPU compute processes after positive completion.

The A/B columns below are medians across the three triplets (A is the mean of
each triplet's two baseline process medians); acceptance uses each individual
triplet, retained in [results.json](results.json), not the aggregate.

| Case | Rows | A (µs/kernel) | B (µs/kernel) | Individual B/A range | Max A drift |
| --- | ---: | ---: | ---: | ---: | ---: |
| `prep_both` | 1 | 9.0486 | 9.0331 | 0.99828–1.00015 | 0.302% |
| `prep_combine` | 8 | 7.1241 | 7.1393 | 0.99943–1.00468 | 0.953% |
| `prep_both` | 37 | 10.3400 | 10.2827 | 0.97525–1.04324 | 1.194% |
| `prep_inject` | 9 | 7.6698 | 7.6658 | 0.99806–1.00113 | 0.436% |
| `prep` | 5 | 6.5105 | 6.5158 | 0.99535–1.00176 | 0.108% |

The scalar implementation adds exactly one F32 inverse RMS per stream row
when injection is present, after alignment of the existing output sections.
Legacy blob sizes and zero launch scratch remain unchanged.

## Source provenance

The baseline is `7e34a9e3` plus the full integrated wave-4 patch (EXL3 3inst,
HC norm/fold and MXFP8 layouts), SHA-256
`f31a20ee585bc2a1fabe379de7f8185f8c06aae2a4e3038555219a75a3d4a309`.
Candidate code delta SHA-256 is
`4870da2e01f0ae9e52a88e04938278aff69e369a3f1b69e85207285a047fb7cc`.
Both benchmark arms use the identical extended collector. The preserved
original warm binary is separate from the comparable collector-only baseline.
The original legacy preparation and cluster source region is byte-identical,
SHA-256 `8e8864ad48aa55f1492f68cea049fa269e694fda055413ff82101a4a072705c2`.

Raw job logs/receipts remain under
`spark-b:~/.local/share/llmp/jobs/u7a-hcprep-*`; benchmark binaries, sample
JSONL, source manifests and timing script remain under
`spark-b:/tmp/llmp-u7a-hc-preparation` and the matching local scratch path.
Only aggregate timing/provenance goes in Git. Sinkhorn remains open; this
spike makes no new-shape or whole-model throughput claim.

## Main's merged adoption checks

The merged candidate builds natively on both Sparks. Main audited all 4,043
unique shared checks (3,556 CPU on Spark B and 487 GPU on Spark A), followed
by 37 Qwen3.8 model checks across both Sparks in disjoint 13/12/12 batches.
All pass with exact inventory coverage and no failures or skips. The model
set includes two existing importer/format comparisons newly included by the
case-insensitive area selection; they are not new tests. Installed waits
returned success, and raw logs/XML remain outside Git for milestone cleanup.

Formatting, REUSE/headers (2,657 files), portability (742 files) and all 126
CPU planner checks from a rebuilt target pass. Workstation checks waited for
the shared measurement lock before running. No full CPU preset build or
all-model milestone sweep ran. The complete source hashes, per-host jobs,
XML/log digests and exact-set audit are retained in [results.json](results.json).

This snapshot also contains the still-unadopted MXFP8 import-layout candidate.
Its failed operator transfer remains recorded; HC preparation's adoption
checks do not convert that failure into a performance pass. Independent
review and challenge are clean, including protected-owner fallback and known
weight-view refusal. Main inspected the final fixture-only corrections.
