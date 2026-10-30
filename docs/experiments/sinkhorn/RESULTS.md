<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Standalone Sinkhorn matrix: native qualification

The bounded standalone `hc_mix` implementation passes its focused native
checks and all nine registered legacy regression triplets on Spark B
(2026-10-30). It removes the primitive's four-stream algorithm restriction
and its artificial 100-iteration admission ceiling. Positive U32 parameter
representation, checked byte extents and actual source/output storage now
bound the generic implementation. Full fused HC preparation, carry layout
and component-schema restrictions remain open as listed in the
[protocol](README.md#explicit-remaining-work).

## Registered legacy regression screen

The [prospective protocol](README.md#prospective-regression-screen) was fixed
before execution: identical collector, original four-stream helper,
20 iterations, epsilon 1e-6, three A/B/A triplets per row count, four warmups
and seven samples per process. Each sample replays 128 graphs with 128 kernel
nodes each. The table reports the median of seven samples in ns/kernel.
All ratios satisfy B/mean(A1,A2) <= 1.10 and all bookend movement satisfies
abs(A2-A1)/mean(A1,A2) <= 10%. The first triplet is included.

| Rows | Triplet | A1 ns | B ns | A2 ns | B/mean(A) | Bookend movement |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1650.227 | 1664.697 | 1663.482 | 1.004734 | 0.8001% |
| 1 | 2 | 1665.916 | 1657.668 | 1664.729 | 0.995404 | 0.0713% |
| 1 | 3 | 1655.752 | 1648.709 | 1665.609 | 0.992791 | 0.5936% |
| 9 | 1 | 1696.893 | 1680.758 | 1695.264 | 0.990967 | 0.0960% |
| 9 | 2 | 1679.271 | 1680.619 | 1695.268 | 0.996058 | 0.9481% |
| 9 | 3 | 1688.436 | 1696.254 | 1695.273 | 1.002600 | 0.4042% |
| 512 | 1 | 6510.582 | 6513.453 | 6522.223 | 0.999547 | 0.1786% |
| 512 | 2 | 6517.623 | 6520.233 | 6515.067 | 1.000597 | 0.0392% |
| 512 | 3 | 6568.996 | 6567.781 | 6572.562 | 0.999544 | 0.0543% |

All 27 processes completed; no timing retry or excluded sample. Each process
validated a direct launch against the symmetric quarter-weight oracle,
poisoned-output capture replay, and every timed batch against the exact direct
output. Across both arms and all triplets, the output SHA-256 values were:

| Rows | Fixture bytes | Output SHA-256 |
| --- | --- | --- |
| 1 | 268 | `aabda1bd2fc0e5fde6830b1f0be9c7a77b34f77c9c0dc279b01eb642d5f16853` |
| 9 | 1548 | `cf62111b9b5039b2df5953896714464c80361ca7fe1afd3394e1321d8a7db4e3` |
| 512 | 82028 | `292d6b9c66e2be41bc63162a8a447f530de4e86d22134f0a45cf6930efda30d9` |

Device scratch is zero. These results qualify the unchanged legacy route
against regression; they make no new-shape throughput or whole-model speed
claim. The full shared suite and touched Dsv4 model checks belong to the
merged integration check.

## Focused native checks and retained failures

All 49 `GgmlLowerDsv4Test` cases and five selected `GgmlLowerDsv4Gpu` cases
passed across the initial run and the two affected-test reruns. No skips.
The GPU set is `SinkhornPrimitiveMatchesNativeHelperAndChangedInputCapture`,
`GenericSinkhornMatchesReferenceDecompositionAndJoinedReplay`,
`GenericSinkhornNonfiniteClassificationFollowsPortableSoftmax`,
`GenericSinkhornGridStrideWritesEveryRowWithinItsFundedOutput`, and
`HcCarriesAndDownstreamOwnersMatchExistingHelpers`.

The finite table covers 1/2/3/4/5/8/17/33/65/257 streams, 1/3/9 rows,
1/2/5/20/101/1025 iterations, packed/matrix-only/explicit-offset inputs,
zero/negative-zero/nondefault epsilon, changed-input capture replay and both
unequal owner views. Both FP64 reference and portable CUDA comparisons pass
absolute error <= 1e-6. Separate three/four-stream controls match portable
classification for NaN, +Inf, all -Inf and all-NaN columns. The historical
four-stream helper's NaN behavior remains explicit and unchanged; FP64 is
only the finite, non-overflowing equality oracle. The 65,537-row case writes
every row and preserves both output canaries. Host controls prove full U32
iteration metadata without execution, offset/stride/alias/view refusals,
ordinary output allocation with no additional roots, and rejection of a
one-byte-short activation allocation. Existing target/draft lowering,
physical backing, owner-count and fallback checks pass.

The first native build failed on a missing `Addresses` field initializer in
a new fixture. The second failed on four fixture calls passing an expected
`Graph` without unwrapping it. Production compiled; both test-only compile
fixes were applied and the third build passed. The first functional run
passed 52/54: the funding test incorrectly treated `WrittenBytes` (an
extra-storage override) as total root bytes, and the joined numerical fixture
incorrectly tagged data as owner 0, so the cross-owner reader was correctly
refused. The repaired fixtures assert ordinary root bytes and exact rounded
placement, and declare joined inputs before both owner views. A native
rebuild and only these two affected tests then passed. No production logic
changed in response to those fixture failures. All failure receipts remain
outside Git with the successful receipts.

## Provenance

Host `spark-b` (`spark-56f5`), NVIDIA GB10, Ubuntu 24.04.5,
kernel `7.0.0-1019-nvidia`, driver `580.178.04`; collector API versions
13000 driver / 13040 runtime. SDK `aarch64-8486b6bf58a61039`, native
`sm_121` build. Installed supervised jobs used shared holds for native builds
and functional tests, then an exclusive hold for timing; every job was
positively waited. Final `busy` returned free with zero running/waiting
shared/exclusive jobs and zero GPU compute processes.

The original collector binary and 847 production/build source hashes were
saved before modifying the warm source. The new collector alone was built
against that unchanged baseline; all 847 hashes remained identical and
matched baseline Git tree `95537c385033e9e5fff7d7608f3e97724100f947`.
Only then was the integrated candidate source checksum-synchronized, excluding
`.git`, `/build` and `.env`. No build directories were copied.

| Identity | SHA-256 |
| --- | --- |
| Identical collector source | `40e911f355dbce20f43d55817cab10ad4491a55b27fd888d2ed3b40fbd4f749a` |
| Baseline executable | `92f03892abd0808592c25aaf34f9fe63cb26fbfa5354ca67bf10290dc90cc045` |
| Candidate executable | `506c224c425ff9af8781f46d25de8ebf5c558fb5f2320cf4e2cbd7138349a93a` |
| Baseline registry | `c18b6a47ab7526bcbf0dfe1186581039b1faa968b31f075002a1394ef9dd8ce0` |
| Candidate registry | `84cc649ad7c12b8c699dbfbed575739747d8b7e7c3ff27b7b2777f408e82e14c` |
| Candidate module source digest | `19d90f7390c6c92df791982468409da7a6c4cf9e72acfa20e38ed86fc3fd89df` |
| Reviewed generic CUDA source | `23bf1a4f726219d3b0e0239cb6bf3b7394b3d8251166421e741a91c9da6245b3` |

The exact original file, arithmetic-body and launcher hashes remain those
[recorded before execution](README.md#source-provenance-and-unchanged-legacy-regions).
The production baseline includes the reviewed HC preparation and unadopted MX
layout patch; this screen does not qualify the MX layout. The remote checkout's
Git version is stale; the verified source tree and executable/registry hashes
above identify the compared artifacts.

Raw samples and full supervisor receipts are in
`/tmp/llmp-sinkhorn-evidence` on the workstation and
`/tmp/llmp-sinkhorn` plus installed job records on Spark B. Jobs are
`u7a-sinkhorn-baseline` (pass), `u7a-sinkhorn-candidate` (compile failure),
`u7a-sinkhorn-candidate2` (compile failure), `u7a-sinkhorn-candidate3` (pass),
`u7a-sinkhorn-focused` (52/54), `u7a-sinkhorn-fixture-fix` (build + 2/2 pass)
and `u7a-sinkhorn-screen` (27 processes / nine triplets pass).

## Main merged adoption checks

Main's complete native builds passed on both Sparks, followed by the shared
suite partitioned across the hosts: 3,558 CPU cases on Spark B and 490 GPU
functional cases on Spark. The 35 affected DeepSeek/DSpark model cases passed
on Spark B in two bounded batches (28 plus seven lowercase-name cases).
Every executed XML identity was matched against the final 4,295-test inventory;
there were no missing or extra cases, duplicates, failures, errors or skips.
Main independently repeated that identity audit. The combined-label spelling
`unit;models` is normalized when deriving the model union.

All installed waits completed positively. Jobs were
`m35-wave6-main-build-a` / `m35-wave6-main-build-b` (shared native builds),
`m35-wave6-shared-cpu` (shared, 58s), `m35-wave6-shared-gpu` (shared functional
GPU set, 9m), `m35-wave6-models-dsv4` (exclusive, 9m), and
`m35-wave6-models-lowercase` (exclusive, 12s). Source identity is the checked
manifest, not the stale Git version in either warm checkout. All 22 changed
production source hashes matched main and both checked hosts; that manifest's
SHA-256 is `26cbaa4539ab59ae64a8cc3fbf7e1ca3bf3e359d209bab47ac5ec38374a52ef7`.

The exact aggregate audit is retained at
`/tmp/llmp-m35-orchestrator-W5cvJM/wave6-final-audit.json`, SHA-256
`014a8d8963b1c30a957a12361319d9051ed7022ca250f71328fb5a9449929884`.
The inventory SHA-256 is
`cc627357af77ee47bc461bb64275092be4a494977702b55d9f3b1951fed0a1a7`.
The complete source checked includes the unadopted MXFP8 layout candidate;
these Sinkhorn checks do not adopt or qualify that separate layout change.

Under the workstation's shared host lock, main also passed changed-source
formatting, REUSE/header checks (2,663 files), portability boundaries (744
files), and all 49 freshly rebuilt CPU lowering cases. No workstation GPU
run or full CPU-preset build was needed for this slice. Independent whole
adversarial review and the focused nonfinite-logic follow-up are clean.
