<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# QSA preparation/pooling results

The pre-review candidate passed native focused checks and all 18 registered
legacy timing triplets on Spark A (`spark`, GB10), 2026-10-30. Independent
review found two defects; their repairs now pass a fresh native build and
13 focused CTest identities. Independent repair review closes both findings;
the orchestrator’s final merged checks pass. This is shared-operator qualification,
with no whole-model or new-shape throughput claim.

## Correctness and physical contracts

The three touched targets built natively in `qsa-prep-native-03` using the
pinned AArch64 SDK `8486b6bf58a61039`. Earlier native attempts found only test
integer-conversion and initializer warnings; these were corrected before the
passing build. No numerical or timing bound changed.

`qsa-prep-focused-01` passed **12 CTest identities**, with no skips: six CPU
unit identities and six GPU identities, selected from the pinned CTest JSON
inventory by their freshly rebuilt executable command paths. Other matches
from the warm build were excluded. The [machine-readable aggregates](results.json)
include the exact names and executable SHA-256s.

These passes precede both review repairs. Streaming pool weights now require
contiguous storage: zero/padded strides otherwise passed binding while the
kernel read consecutive floats. The shared generic RMS now uses FP64 square,
accumulation, reduction and normalization, rounding its factor once to F32.
The previous unbroken F32 lane sum fails the analytic 2^21-wide, 24 MiB case
at NMSE 3.807148721e-6 against the unchanged 1e-6 bound. New physical and
analytic poisoned-replay controls pass; see the
[repair contract and prospective checks](README.md#review-repair-and-prospective-regression).
The frozen pre-repair sources, receipts and timing evidence remain intact.
Legacy kernel definitions and launch callbacks are byte-identical to baseline
`34f1fe9d`; wider accumulation changes only the new generic helper.

The new selected GPU identity contains eight shape cases: prep and pool at
widths 18/66/513/1058, rotation spans 16/34/128/1024, offsets 2/2/4/2 and
pooling ratios 1/33/37/65. Each case executes its actual selected plan directly
and replays the same capture twice with changed inputs and poisoned outputs.
The independent FP64 scalar oracle meets the unchanged prep NMSE <=1e-6 and
BF16 pool NMSE <=1e-5 limits; incomplete block rows stay exactly poisoned.
These 24 executions are subcases, not 24 separate CTest identities.

Exact measured activation funding passes and one byte less refuses. Incorrect
position metadata, borrowed block state, malformed/overflowing physical
descriptors, aliases and stale or one-byte-short parents refuse. Existing
QSA staging, legacy prep/pool, selection and attention controls also pass.

## Review repair verification

`qsa-prep-repair-native-01` rebuilt all three touched targets on Spark A.
`qsa-prep-repair-focused-02` then passed **13 CTest identities** (six CPU and
seven GPU), no skips, in 7.54 seconds. The pinned CTest JSON inventory selected
only the freshly built `ggml_lower_qwen38_test` and `qwen38_fast_test`, including
CMake's `TEST_EXECUTABLE` wrappers, excluding ten stale executable matches.
The first focused launch failed before any test ran because the inventory
parser initially missed those wrappers and created no selection list; its
receipt remains preserved. No source or acceptance limit changed to repair
that launcher error.

The new wide identity passes its exact 24 MiB analytic case, changed-tail
replay and finite 1e20 replay, each with poisoned output and NMSE <=1e-6.
These three executions are subcases of one identity. The existing eight
small/irregular selected-plan cases still pass their unchanged 1e-6/1e-5
bounds, funding, ownership and poisoned replay controls. Pool-weight stride
and current/short-parent controls pass in the rebuilt CPU test.

The 13 touched source/build-input files match the local manifest on Spark:
`43d2c2ebc8a1761c5d8ff773dd46485aeda8b4718f33575a1a711d77c49fba8b`.
Exact file and executable hashes are under `repair_verification` in
[results.json](results.json); historical hashes above remain pre-repair.
Both frozen pre-format test files were retrieved individually. Pinned formatting
changes only whitespace; separate repair diffs contain only the new physical
controls and wide analytic test. Local raw proof is in
`/tmp/llmp-qsa-evidence/{pre-format,formatted-pre-repair}/`,
`formatting-provenance.json` and the per-file `.format-only.diff` and
`.review-repair.diff` files. No production or test source changed after this
passing build. Independent repair review closes both findings and verifies all 13 source/build
hashes, unchanged legacy bodies/launches and the passing controls.

## Legacy regression screen

The [prospective protocol](README.md) remained unchanged. The representative
prep256 triplet passed before expansion. All 18 individual triplets satisfy
candidate/bookended-baseline <=1.10 and baseline movement <=10%. Ratios span
**0.976391–1.015498**; maximum baseline movement is **3.15550%**. Both arms
retain matching logical-output hashes, independent uniform-input scalar
validation and exact direct/poisoned/timed replay outputs.

Each process records seven measured samples after four warmups, with 64
captured launches and 64 replays per sample. Table values are process medians
in nanoseconds per kernel; no median across triplets hides individual results.

| Case | Triplet | Baseline before ns | Candidate ns | Baseline after ns | Ratio | Movement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pool1 | 1 | 4289.914 | 4386.344 | 4348.891 | 1.015498 | 1.3654% |
| pool1 | 2 | 4343.351 | 4353.875 | 4359.805 | 1.000528 | 0.3781% |
| pool1 | 3 | 4347.945 | 4293.391 | 4344.789 | 0.987811 | 0.0726% |
| pool17 | 1 | 4382.398 | 4382.305 | 4367.828 | 1.001644 | 0.3330% |
| pool17 | 2 | 4385.195 | 4355.859 | 4366.922 | 0.995384 | 0.4176% |
| pool17 | 3 | 4382.688 | 4382.344 | 4353.438 | 1.003269 | 0.6696% |
| pool512 | 1 | 8705.742 | 8697.461 | 8606.367 | 1.004784 | 1.1480% |
| pool512 | 2 | 8604.867 | 8676.313 | 8643.695 | 1.006033 | 0.4502% |
| pool512 | 3 | 8668.844 | 8615.867 | 8605.774 | 0.997518 | 0.7302% |
| prep128 | 1 | 1343.391 | 1343.875 | 1343.828 | 1.000198 | 0.0326% |
| prep128 | 2 | 1312.727 | 1343.875 | 1343.398 | 1.011906 | 2.3095% |
| prep128 | 3 | 1344.422 | 1312.437 | 1343.922 | 0.976391 | 0.0372% |
| prep256 | 1 | 2016.578 | 2047.602 | 2045.648 | 1.008118 | 1.4312% |
| prep256 | 2 | 2016.680 | 2058.367 | 2081.336 | 1.004568 | 3.1555% |
| prep256 | 3 | 2038.992 | 2031.555 | 2016.633 | 1.001845 | 1.1026% |
| prep512 | 1 | 5271.852 | 5253.774 | 5276.664 | 0.996116 | 0.0912% |
| prep512 | 2 | 5279.242 | 5262.328 | 5295.844 | 0.995231 | 0.3140% |
| prep512 | 3 | 5247.781 | 5293.656 | 5280.789 | 1.005579 | 0.6270% |

## Provenance and remaining work

Baseline: `34f1fe9d` plus the identical collector and its CMake target only.
Candidate source and executable were frozen before switching the warm build
to that baseline. Source-manifest and collector hashes, fixture sizes, CUDA
driver/runtime versions, registry digests and output hashes are retained in
[results.json](results.json). Runtime reports CUDA driver API 13000 and
runtime 13040. The source snapshot includes the exact tested source; subsequent
formatting of the test-only warning repairs changes no production code.

- Baseline executable SHA-256:
  `f12dd84bab6fc281e6042cbfc10a924cfe29d1d3386db23741526a4cc05a5eb8`.
- Candidate executable SHA-256:
  `3fe2de4e7d6ae41cd11f6fdbcfd5bebcbb176948f791d81492cb48ac45449459`.
- Exclusive successful jobs: `qsa-prep-screen-first` and
  `qsa-prep-screen-remaining`. No build overlapped either job.

Raw process samples, outputs, supervisor receipts and frozen sources/binaries
remain outside Git at `spark:/home/pmeenan/scratch/qsa-preparation-20261030/`
and workstation `/tmp/llmp-qsa-evidence/`. Both failed native-build receipts
are retained. Final merged shared and affected-model checks pass; no new model capability
or QSA attention-head extension is claimed.

## Merged verification

Both Spark native builds, 4,082 unique shared checks, 168 affected-model checks
and 278 scoped x86 CPU controls pass, with no skips. The shared result combines
the final 3,572 CPU checks with 255 GPU checks per Spark; the two CPU-only
assertion repairs leave each host’s 37 GPU executables byte-identical. This is
not a new GPU rerun or a claim of cross-host binary identity. See the
[merged verification record](../../m35-record.md#memory-modes-and-u1u10).
