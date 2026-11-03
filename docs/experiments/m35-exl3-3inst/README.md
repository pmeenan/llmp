<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# 3inst EXL3 device coverage

This U7d slice adds 3inst K2/K3/K4 to shared packed GEMM, multi-GEMM and
reconstruction. GEMV is K4 only, exactly as the pinned upstream selector;
K2/K3 select real GEMM fallback. The format supplies three physical parts,
with no synthetic marker. Codebook identity is explicit in lookup, occupancy,
pairing and tuning qualification; existing MCG pins and numerical goldens
remain unchanged. Mul1 and other 3inst rates remain unsupported on device.
This is synthetic operator coverage, not new model qualification.

## Bounded screen declared before timing

Run `llmp_exl3_rate_screen` on spark-b under the installed exclusive GPU job,
with a 600-second timeout, after focused correctness passes. Compare MCG and
3inst at K2/K3/K4 on synthetic KxN=256x384,1536x2304,4096x12288 and
rows=1,4,8, F32 output. Each admitted GEMV is compared against default packed
GEMM on identical nonzero operands (same codebook); unsupported/refused GEMV
is recorded with configuration -1 and the real GEMM timing. K4 is the actual
same-operand control, not a checkpoint or quality comparison. No claim that
MCG and 3inst encode the same weights follows from matching packed bytes.

Ten warmup pairs precede three alternating-order batches of 100 launches;
report median wall microseconds including dispatch and final completion.
GEMV/GEMM relative L2 must be <=2^-8. CPU-oracle correctness, partial
reconstruction, guarded bounds and binding refusal are separate focused tests.
The performance screen records behavior and flags >10% regressions for review;
it does not publish speed ranks, create pins or qualify an entire model.
Raw output and logs stay outside Git. Source, harness, build environment and
compact aggregates will accompany the completed result.

## Correctness investigation

The initial operator oracle exposed an input-upload ordering defect in the
existing test helper, not a demonstrated kernel defect ([RE-064](../../rough-edges.md#re-064-pageable-cuda-uploads-can-race-a-nonblocking-consumer-stream--2026-10-30-status-worked-around)).
On spark-b, jobs `exl3-3inst-oracle1` and `exl3-3inst-oracle-stress` reported
3inst K2 tile1/F32 errors at 384x512 rows8 and 256x384 rows9, respectively.
Ten intervening uninstrumented repetitions passed. Racecheck reported zero
shared-memory hazards; initcheck passed 20 repetitions. A temporary direct
same-allocation split-K witness passed 10,000 launches and was then removed.
Completing each pageable upload on its producer stream before launching on the
provider's nonblocking stream made the full independent CPU oracle pass all
100 repetitions (`exl3-3inst-oracle-fixed100`). The benchmark helper now has
the same completion before warmup/timing. No tolerance or upstream kernel body
changed; previous MCG measurements are retained as recorded.

All these job timestamps are EDT (UTC-4), 2026-10-30. Raw logs remain under
`/home/pmeenan/.local/share/llmp/jobs/` on spark-b, outside Git.

## Completed result

The final native focused set passed 73/73 tests, the source mechanism suite
passed 61/61, and the four synthetic trellis selection/reconstruction/product
checks passed 4/4. The new 3inst product oracle also passed 100 consecutive
repetitions after producer-stream upload completion. Guarded VMM edges cover
all three new variants and legal packed shapes/configurations; selected-source
tests cover exact codebook capacity, three physical parts, real low-bit GEMM
fallback, mixed-codebook refusal and binding/scratch overlap refusal.
Existing MCG numerical goldens and tuning records were not repinned.

The declared screen completed all 54 cases on spark-b at 14:14 EDT on
2026-10-30. The 18 3inst K2/K3 cases used GEMM fallback. All nine 3inst K4
cases admitted real GEMV; its GEMV/GEMM time ratio ranged from 0.335 to 0.857,
with maximum paired relative L2 0.0003063 (limit 0.00390625). Across all 33
admitted GEMV pairs, none was more than 10% slower than its GEMM control.
The remaining three fallback cases were MCG K3 at 4096x12288, following the
existing upstream selector. These are same-operand path comparisons, not
comparisons of quantization quality between codebooks.

| Codebook/rate | Cases | GEMV / GEMM fallback | GEMM time range, us | GEMV/GEMM ratio range |
| --- | ---: | ---: | ---: | ---: |
| MCG K2 | 9 | 9 / 0 | 14.375–114.516 | 0.356–0.857 |
| MCG K3 | 9 | 6 / 3 | 14.646–115.260 | 0.418–0.832 |
| MCG K4 | 9 | 9 / 0 | 14.375–120.506 | 0.349–0.857 |
| 3inst K2 | 9 | 0 / 9 | 14.374–111.383 | — |
| 3inst K3 | 9 | 0 / 9 | 15.552–123.791 | — |
| 3inst K4 | 9 | 9 / 0 | 14.381–117.248 | 0.335–0.857 |

Raw run receipts outside Git record source/harness/binary
hashes, final checks, and per-case measurements. The native
`component_runner_qwen2_exl3_gpu_test` target also built successfully. The
full shared suite and affected model-test union remain the orchestrator's
merged-tree check; no new 3inst checkpoint or model is qualified here.
Mul1, higher 3inst rates and model-level/prefill competitiveness remain
subsequent coverage and performance work.

## Source and license closure

The upstream pin remains `6b84a21b6f1e5da3f291b9e1019061f0de788279`.
Three additional 11-line instantiation units are retained under the audited
upstream MIT license; their includes use the existing retained closure:

| Unit under `exllamav3/exllamav3_ext/quant/comp_units/` | SHA-256 |
| --- | --- |
| `exl3_comp_unit_2_cb0.cu` | `c722f5fe9d0d8359eff035c194cf4144b70e90663a38b585eef9fa6dcebe1911` |
| `exl3_comp_unit_3_cb0.cu` | `8bde236973f6bb9f6884488bab1be6cfe4e1e9ea8b7a82ef7281fe3542c70b2a` |
| `exl3_comp_unit_4_cb0.cu` | `6a5d54ff1c4b2943670988852781d4f80b94d78eab03ebd6da7e8c725dfed16e` |

Patch `0005-llmp-3inst-instances.patch` extends build/instance lookup only,
with SHA-256 `e2284400973011ec9355b26c620e978311ed0159abdb9bea8f4a94e0a968b610`.
The final prepared tree is
`1a737641bf025c2f7d2eca4bed3e52f42818e2a75483a9d033989e14981dfc10`;
no upstream kernel body or license tier changed. The final receipt reports
this exact locked, unmodified tree and core/MIT classification. Its remote
Git version is stale because source synchronization excludes `.git`; the
local base and changed-source hashes in the external run receipts identify this slice.
Post-check review corrected comments in the test table header and the
capability/template identity strings in `implementations.cc` to state exact
codebook/rate coverage. Dispatch, arithmetic and kernel bodies are unchanged.
The result manifest preserves the measured implementation hash and separately
records the reviewed identity-text correction; merged checks cover that
metadata change.


## Post-screen format-boundary correction

The integrated portability gate found backend-specific codebook names in
shared tuning. The correction makes `format::Codebook` the canonical numerical
identity, with the same explicit values 0/1/2/3 and no compatibility alias.
The format layer owns validation and the encoding-to-codebook query. Its query
returns `kNone` for a valid codebook-free encoding and no value for unknown
encodings or malformed codebook/rate metadata. Registry matching consumes that
identity without naming a backend encoding; engine and planner use format-owned
validation. Missing qualified weights and mismatched duplicate metadata refuse
qualification. Artifact strings, format bytes, numerical kernels and MCG
qualification semantics remain unchanged.

The new format identity/value test and malformed tuning-metadata test accompany
this correction, along with the boundary acceptance/refusal test. The four
changed shared files pass a targeted local boundary scan; native/CPU tests and
the full boundary gate are left to the orchestrator's merged checks. The
post-screen hashes are recorded separately in the external run receipts; original measured
source and binary hashes are retained, including the benchmark and oracle whose
type spelling changed after measurement.

## Merged validation for adoption

Main built the integrated candidate natively on both Sparks. On Spark A,
all 4,038 unique shared checks (3,551 CPU and 487 GPU) and the 50 selected
EXL3/Qwen2/dense/serving model checks pass, with exact inventory coverage
and no failures or skips. Installed job waits returned success. Local
portability checks cover 327 cases from nine rebuilt CPU targets, 16 Python
boundary controls, formatting, and the 2,654-file REUSE/header scan.
The broader CPU regex also executed 94 checks from existing binaries;
those are excluded from the fresh candidate count.

The checked snapshot also includes the reviewed F32 HC work and the still
unadopted MXFP8 layout candidate. Its 83-file non-document source manifest,
receipt hashes and per-host checks are preserved in the external run receipts; these
checks do not qualify the rejected MXFP8 vector performance transfer.
Independent review and challenge, including the post-screen format identity
and contradictory-metadata fixes, are clean. No full all-model or full CPU
preset build was run for this slice.
