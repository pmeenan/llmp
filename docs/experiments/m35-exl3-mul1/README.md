<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Mul1 integer EXL3 device coverage

This slice extends the shared EXL3 source to mul1 integer K1 through K8.
The pinned upstream supplies packed GEMM and multi-GEMM instantiation units
for all eight rates, plus real shuffle GEMV for K2/K3/K4. K1/K5/K6/K7/K8
therefore use packed GEMM; an upstream shape refusal also keeps GEMM fallback.
Both reconstruction kernels use the existing audited templates at every rate.
The format already represents integer K1..8 and the mul1 marker: four physical
parts with actual per-rate extents. Half-integer packs require format work and
are outside this slice, as are additional 3inst rates.

Existing MCG/3inst arithmetic, numerical goldens, checkpoint pins, measured
ranks and frozen tuning data are unchanged. Frozen tuning remains MCG-only;
new mul1 operators use measured device occupancy, never another codebook's
pin. The prepared-source digest and capability text change, so stale exact
source qualifications must refuse. No new model quality or model speed claim
follows from this synthetic operator coverage. There is no persistent weight
expansion, hidden workspace or new model-specific dispatch.

## Prospective bounded operator screen

Declared before any mul1 timing. After focused correctness passes, run
`llmp_exl3_rate_screen` in an installed `spark-job --gpu --timeout 600` on the
assigned Spark. The fixed inventory is 126 cases: MCG and 3inst K2/K3/K4
(54 historical controls) and mul1 K1..8 (72 new cases), each on KxN =
256x384, 1536x2304, 4096x12288 and rows = 1, 4, 8, F32 output. This executes
the actual upstream production kernels through llmp launchers and occupancy
selection, with deterministic nonzero packed weights and signed activations.
No checkpoint substitution or cross-codebook weight equivalence is implied.

Each admitted GEMV is compared with the default packed GEMM on identical
operands. Record codebook, rate, shape, row count, chosen tile/configuration,
blocks, both times and paired relative L2. Absent/refused GEMV uses configuration
-1 and real GEMM time; its zero GEMV timing is a missing-path sentinel, never
performance evidence. Ten warmup pairs precede three alternating-order batches
of 100 launches; report median wall microseconds including dispatch and final
completion. The existing paired relative-L2 bound remains 2^-8. Review any
admitted GEMV more than 10% slower than GEMM; do not publish new speed ranks,
repin algorithms or claim model qualification. Inspect failures without changing
tolerances after seeing outcomes. An unchanged case cannot be dropped to pass.

The independent correctness gate is the pre-existing pinned CPU decoder
(`kernels/reference/decode_exl3.cc`, MIT AND Apache-2.0) and its existing
codebook goldens, followed by the test's F64 product oracle, with existing
bounds unchanged. Mul1 exercises all eight rates on 256x384, 384x640 and
384x512, rows 1/2/8/9/17, F16/F32 results, every legal tile and both real GEMV
configurations, paired products and different-codebook controls. Reconstruction
covers full and partial columns plus fused transforms. Guarded VMM probes add
all mul1 rates, both edge placements and legal launch configurations.

Selected-source controls cover actual part byte extents, missing/duplicate
parts, per-codebook/rate/output occupancy, missing capacity, correct owner,
changed-source refusal, scratch sizing/alias refusal, uncapturable selection,
and refusal to borrow MCG tuning. The final focused union passes 52/52 tests,
the exclusive trellis set 6/6 (including existing checkpoint controls), the
source mechanism 61/61, lock/receipt 2/2, and the focused nine-target compile/link
closure. No failures or skips remain. Main's merged-tree checks pass as recorded below.

## Completed operator screen and validation

The declared screen completed all 126 unique cases on spark-b at 18:04 EDT
(UTC-4), 2026-10-30. Mul1 has 24 admitted GEMV cases and 48 GEMM fallbacks;
its GEMV/GEMM time ratios are 0.3330–0.9043 and maximum paired relative L2
is 0.0003102 (bound 0.00390625). Across all codebooks, 57 GEMV pairs and
69 real GEMM fallbacks completed. No admitted GEMV was more than 10% slower
than GEMM. Mul1 K3's three large 4096x12288 cases follow the existing upstream
shape refusal. K1/K5/K6/K7/K8 have no GEMV and their timing remains GEMM-only.

| Mul1 rate | Cases | GEMV / GEMM fallback | GEMM range, us | GEMV/GEMM ratio |
| --- | ---: | ---: | ---: | ---: |
| K1 | 9 | 0 / 9 | 16.319–119.629 | — |
| K2 | 9 | 9 / 0 | 14.375–114.831 | 0.3348–0.9043 |
| K3 | 9 | 6 / 3 | 16.214–120.085 | 0.3335–0.8768 |
| K4 | 9 | 9 / 0 | 15.654–126.307 | 0.3330–0.7861 |
| K5 | 9 | 0 / 9 | 16.405–143.967 | — |
| K6 | 9 | 0 / 9 | 16.415–155.826 | — |
| K7 | 9 | 0 / 9 | 18.460–189.808 | — |
| K8 | 9 | 0 / 9 | 15.984–202.681 | — |

The target was NVIDIA GB10 / SM121 / 48 SMs, Ubuntu 24.04.5, glibc 2.39,
NVIDIA 580.178.04, SDK `aarch64-8486b6bf58a61039`, NVCC 13.4.92 and Clang
22.1.8. [Compact aggregates and provenance](results.json) retain the frozen
screen inventory, controls, source/binary/build-receipt hashes and job receipts.
The exact source and binary manifests matched before and after the screen.
Remote Git still names `61f8426f`; the real isolated local base is `21e36ca3`.
The result's source hashes identify the actual synchronized bytes.

Two failures are retained. The first configure found predecessor source
`decode_iq1.cu` left outside this slice's module inventory; guarded source
mirroring fixed it before compilation. The first focused run passed 25 checks
then aborted in the new test, which dereferenced a correctly refused source
factory after zeroing required capacity. The correction explicitly checks that
refusal and separately changes valid capacity from 48 to 96 for the identity
control. Root independently reviewed this fixture-only correction; the repaired
test and complete 52-case focused union pass. Production code, goldens, tuning,
measured ranks and tolerances did not change.

After the screen, two assertion diagnostics adopted the existing D-083
`Failed` helper. Only `exl3_selected_test` was rebuilt and its repaired case
rerun successfully; the benchmark binary is unchanged. Results distinguish
measured and final diagnostic source/binary hashes. Independent whole review
was otherwise clean. Local checks also verified the source-lock schema,
41 retained archive files (LICENSE plus 40 source/header files), the 42-file
compile/include closure, complete archive/patch replay, format and whitespace.
These operator results do not qualify new models, quantization quality, or
end-to-end/prefill competitiveness. Raw logs stay outside Git.

## Integrated verification

Main built the combined mul1, QSA-indexer and Q-head source natively on both
Sparks. All 4,067 unique shared tests and the exact 125-test affected-model
union pass, with no failures, errors, skips, duplicates or omitted cases.
The model union contains 50 EXL3/dense/serving controls, 40 Qwen3.8 controls
and 35 DeepSeek/DSpark controls. Two malformed runner attempts executed zero
tests and are excluded; corrected jobs produced seven fresh, exact XML reports
and positive supervisor completion.

Workstation checks ran under `hostlock shared`: formatting, pinned REUSE,
2,679-file headers, 745-file portability boundaries and 230 freshly rebuilt
focused CPU tests pass. The first CPU configure needed the declared source
preparation task; preparation and the final fresh build/check completed.
The 31-path production/build/test manifest SHA-256 is
`bdbf62a9b142dea7d96b23821191f6eb055d51b01fcc732dd2ca429f920477b1`.
Main independently audited exact shared/model coverage; the final model audit
SHA-256 is `3368abd65725750197193aa7fb477416eb782c2d0c93ab1170e94a1e6a480321`.
These integrated checks supplement the isolated operator measurements;
they add no checkpoint-quality or whole-model speed qualification.

## Source and license closure

The upstream pin is unchanged: `6b84a21b6f1e5da3f291b9e1019061f0de788279`.
The archive SHA-256 is
`63c3c7fe4adc281753d1dfd37110f772775a77a6dce72be068b3c23e07a915b0`.
The hash-verified archive's root LICENSE is MIT, Copyright (c) 2025 Turboderp,
with SHA-256 `27a32b6263fcd96c79d3beeecf221c4366780bdf15ad51986f48650bd7369bff`.
The eight new cb2 units contain includes and the same instantiation macro;
K1/K7 rate headers contain only the extern macro. None has an independent
license statement, and every included kernel body was already retained and
audited. The existing core/MIT classification and binary notice obligations
apply. No upstream kernel body, license tier or package obligation changes.

| New file under `exllamav3/exllamav3_ext/quant/comp_units/` | SHA-256 |
| --- | --- |
| `exl3_comp_unit_1_cb2.cu` | `2a3646ad363332cff429ddd174de356ca28500f840c9e0b7d5ab2c75c50d2204` |
| `exl3_comp_unit_2_cb2.cu` | `4d3f082b9b7c744bcb6f86a5ac5213dd9b1d74ffb86aa47558cadcb8dddb418a` |
| `exl3_comp_unit_3_cb2.cu` | `aed62c260b031e36d40f7c21f02afaf22a1333a0a61f8ea9efd793331f2030c6` |
| `exl3_comp_unit_4_cb2.cu` | `c937daea97703a2c91d75262aba886d90fb36f6cf66645cb576f7f47e662a3ea` |
| `exl3_comp_unit_5_cb2.cu` | `763dfed400ecd84a77a0f6f9331a903b7f5cc00272418ddb20cadf397493541d` |
| `exl3_comp_unit_6_cb2.cu` | `9db09ffaefa95fc17110b4fcd8dbc407b37d872ce2142f79f8b5b1c97fb288de` |
| `exl3_comp_unit_7_cb2.cu` | `2ea0a1e4e245cf18963fce6decdbfa658fae1a28f671c375483d968f474c02c7` |
| `exl3_comp_unit_8_cb2.cu` | `768046fb7d290b10d804c98863eef5cc35ac621b661211553f266ca4b5c3c303` |
| `exl3_comp_unit_1.cuh` | `ec583257b5a07d10a0d4fa137822009e89de977190ffce4cb1ebd05296929590` |
| `exl3_comp_unit_7.cuh` | `47b24948304d803fee460f0811b362e8d9f2b311c1d53f65aab493e96adb2be2` |

Patch `0006-llmp-mul1-instances.patch` has SHA-256
`338091f5eaae5d0346c0a7acbb4ecf9fabccaefdf49a584c92b66672346f9079`.
The prepared tree is
`9c8af4e53eed7748226b73ea3c3767b810b4c63daa1c6d5213d000119e0ed871`.
