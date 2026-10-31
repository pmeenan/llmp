<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Complete EXL3 integer device coverage (3inst, MCG, mul1 K1–K8)

This slice extends the shared EXL3 source to complete integer rate coverage
across all three codebooks: `3inst`, `MCG` and `mul1` from K1 through K8
(closing U7d's EXL3 rate coverage item).
The pinned upstream supplies packed GEMM and multi-GEMM instantiation units
for all 24 integer `(codebook, k_bits)` combinations (`3inst` K1..8, `MCG` K1..8,
and `mul1` K1..8), plus real shuffle GEMV for the seven upstream configurations
(`MCG` K2/K3/K4, `3inst` K4, `mul1` K2/K3/K4). The remaining 17 combinations
use packed GEMM; an upstream shape refusal on large K3 shapes also keeps GEMM fallback.
Both reconstruction kernels (`reconstruct_kernel` and `reconstruct_had_kernel`) in
`llmp_exl3_kernels.cu` are instantiated across all 24 variants.
The format already represents integer K1..8 across all three codebooks: four physical
parts with actual per-rate extents. Half-integer packs require format work and
are outside this slice.

Existing MCG/3inst/mul1 arithmetic, numerical goldens, checkpoint pins, measured
ranks and frozen tuning data are unchanged. Frozen tuning remains MCG-only;
new operators use measured device occupancy, never another codebook's pin.
The prepared-source digest and capability text change, so stale exact
source qualifications must refuse. No new model quality or model speed claim
follows from this synthetic operator coverage. There is no persistent weight
expansion, hidden workspace or new model-specific dispatch.

## Prospective bounded operator screen

Prospective protocol `/tmp/protocol-u7d-exl3-all-integer-rates.md`
(SHA-256 `13b6b2f1c6fa25a6dc04c406cb752b36a68a6c56a3f5df84f933bf56739982a8`)
was declared before any new rate timing. After focused correctness passes, run
`llmp_exl3_rate_screen` in an installed `spark-job --gpu --timeout 600` on the
assigned Spark (`spark`). The fixed inventory is 216 cases: `MCG`, `3inst`, and `mul1`
at K1..8 (24 variants total), each on KxN = 256x384, 1536x2304, 4096x12288 and
rows = 1, 4, 8, F32 output. This executes the actual upstream production kernels
through llmp launchers and occupancy selection, with deterministic nonzero packed
weights and signed activations. No checkpoint substitution or cross-codebook
weight equivalence is implied.

Each admitted GEMV is compared with the default packed GEMM on identical
operands. Record codebook, rate, shape, row count, chosen tile/configuration,
blocks, both times and paired relative L2. Absent/refused GEMV uses configuration
-1 and real GEMM time; its zero GEMV timing is a missing-path sentinel, never
performance evidence. Ten warmup pairs precede three alternating-order batches
of 100 launches; report median wall microseconds including dispatch and final
completion. The existing paired relative-L2 bound remains 2^-8 (0.00390625).
Review any admitted GEMV more than 10% slower than GEMM; do not publish new speed ranks,
repin algorithms or claim model qualification. Inspect failures without changing
tolerances after seeing outcomes. An unchanged case cannot be dropped to pass.

The independent correctness gate is the pre-existing pinned CPU decoder
(`kernels/reference/decode_exl3.cc`, MIT AND Apache-2.0) and its existing
codebook goldens, followed by the test's F64 product oracle, with existing
bounds unchanged. The suite exercises all 24 integer variants on 256x384, 384x640 and
384x512, rows 1/2/8/9/17, F16/F32 results, every legal tile and both real GEMV
configurations, paired products and different-codebook controls. Reconstruction
covers full and partial columns plus fused transforms. Guarded VMM probes cover
all 32 probe shapes across all compiled rates, both edge placements and legal
launch configurations.

Selected-source controls cover actual part byte extents, missing/duplicate
parts, per-codebook/rate/output occupancy, missing capacity, correct owner,
changed-source refusal, scratch sizing/alias refusal, uncapturable selection,
and refusal to borrow MCG tuning.

## Completed operator screen and validation

The declared screen completed all 216 unique cases on `spark` on 2026-10-31.
Across all codebooks, 57 GEMV pairs and 159 real GEMM fallbacks completed.
No admitted GEMV was more than 10% slower than GEMM (0 cases > 10% slower; GEMV/GEMM ratios
ranged from 0.2991 to 0.9578). Maximum paired relative L2 is 0.0003102 (bound 0.00390625).
Large 4096x12288 cases for K3 follow upstream shape refusals to GEMM.

### Summary by Codebook and Rate

| Codebook | Rate | Cases | GEMV / Fallback | GEMM range (µs) | GEMV/GEMM ratio | Max Paired Rel L2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MCG | K1 | 9 | 0 / 9 | 14.764–115.452 | — | — |
| MCG | K2 | 9 | 9 / 0 | 14.378–116.178 | 0.3437–0.9578 | 0.0003067 |
| MCG | K3 | 9 | 6 / 3 | 16.310–122.392 | 0.3333–0.9113 | 0.0003058 |
| MCG | K4 | 9 | 9 / 0 | 14.835–116.139 | 0.3334–0.8378 | 0.0003097 |
| MCG | K5 | 9 | 0 / 9 | 16.422–141.949 | — | — |
| MCG | K6 | 9 | 0 / 9 | 16.422–146.286 | — | — |
| MCG | K7 | 9 | 0 / 9 | 18.459–176.489 | — | — |
| MCG | K8 | 9 | 0 / 9 | 14.836–190.568 | — | — |
| 3inst | K1 | 9 | 0 / 9 | 15.264–116.708 | — | — |
| 3inst | K2 | 9 | 0 / 9 | 14.376–113.507 | — | — |
| 3inst | K3 | 9 | 0 / 9 | 16.392–119.667 | — | — |
| 3inst | K4 | 9 | 9 / 0 | 15.265–114.718 | 0.2991–0.8076 | 0.0003063 |
| 3inst | K5 | 9 | 0 / 9 | 16.423–136.351 | — | — |
| 3inst | K6 | 9 | 0 / 9 | 16.421–157.319 | — | — |
| 3inst | K7 | 9 | 0 / 9 | 18.459–182.116 | — | — |
| 3inst | K8 | 9 | 0 / 9 | 16.301–197.762 | — | — |
| mul1 | K1 | 9 | 0 / 9 | 16.359–121.545 | — | — |
| mul1 | K2 | 9 | 9 / 0 | 14.363–115.552 | 0.3357–0.8585 | 0.0002994 |
| mul1 | K3 | 9 | 6 / 3 | 16.351–118.803 | 0.3335–0.7603 | 0.0003102 |
| mul1 | K4 | 9 | 9 / 0 | 16.328–128.191 | 0.3335–0.7547 | 0.0003085 |
| mul1 | K5 | 9 | 0 / 9 | 16.416–144.029 | — | — |
| mul1 | K6 | 9 | 0 / 9 | 16.421–154.022 | — | — |
| mul1 | K7 | 9 | 0 / 9 | 18.471–184.438 | — | — |
| mul1 | K8 | 9 | 0 / 9 | 16.373–201.745 | — | — |

The target was NVIDIA GB10 / SM121 / 48 SMs on host `spark`, Ubuntu 24.04.5 LTS,
NVIDIA 580.178.04, SDK `aarch64-8486b6bf58a61039`, NVCC 13.4.92 and Clang 22.1.8.
[Compact aggregates and provenance](results.json) retain the frozen screen inventory,
controls, and results.
