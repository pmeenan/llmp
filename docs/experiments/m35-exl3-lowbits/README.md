<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MCG EXL3 integer 2/3-bit device coverage

U7d's first EXL3 coverage slice adds integer MCG K2/K3 to the existing
shared packed GEMM, multi-GEMM, GEMV and reconstruction launchers. It
retains the upstream pin `6b84a21b6f1e5da3f291b9e1019061f0de788279`,
full-length FP16 side vectors, existing physical-part bounds and
completion contract. Packed GEMM supports K2/3/4/5/6/8; GEMV supports
K2/3/4 with separate occupancy facts for each rate, output type, row mode
and configuration. Existing frozen tuning records are unchanged; newly
covered products use actual-device occupancy defaults. Generic prefill
continues to use packed GEMM unless an existing reconstruction pin covers
its complete shape.

The new source patch adds only instantiations and lookup tables. Four
additional upstream K2/K3 unit/header files contain includes and instance
macros, carry no independent license statements, and use the already
audited headers under the root MIT license. The source-lock entry records
the new kept/patched tree and patch hashes; no upstream kernel body changes.

## Correctness and scope

The CPU decoder independently extracts circular trellis bit windows and
applies scalar codebook decoding. Existing exact rotated reconstruction
controls now include K2/K3, including nonzero-column partial slices; fused
reconstruction retains its existing F16 error bounds. New synthetic
256x384, 384x640 and 384x512 products exercise rows 1/2/8/9/17 with F16/F32 outputs,
both GEMV configurations and every divisible GEMM tile shape, plus
paired products, against the CPU decoder's original-basis weights
and an F64 dot product. The existing relative RMS bound is 2^-8 and the
largest error bound is 2^-5 times the reference row RMS. Selection controls
cover unsupported codebooks/rates, exact physical-part sizes, missing
parts, absent per-rate occupancy, K3's upstream GEMV refusal with a packed
GEMM fallback, and refusal to borrow frozen higher-rate tuning records.

Unmapped-granule operand probes also cover K2/K3 at 384x512, and the
non-reference prefill default-plan test includes both rates.

The existing K4/5/6/8 fixtures and numerical pins remain controls. This
slice does not qualify a new checkpoint or establish end-to-end model
speed. 3inst codebook-aware dispatch is the next explicit EXL3 slice;
mul1, remaining integer rates and fractional-rate format support also
remain outside this result. EXL3 prefill competitiveness remains separate.

## Bounded operator screen protocol

Fixed before the first run: `llmp_exl3_rate_screen`, on spark-b through
installed `spark-job --gpu`, compares upstream-policy GEMV with the shared
occupancy-selected GEMM using the exact same resident trellis, input and
side vectors for each case. K4 is a same-path control. Rates are 2/3/4,
shapes 256x384, 1536x2304 and 4096x12288, and row counts 1/4/8. Synthetic
inputs are reproducible from the harness seeds; these are not different
quantizations of one model. Both paths write F32. The two outputs must
have relative L2 difference at most 2^-8 before timing proceeds.

Each path receives ten warmup calls, then three batches of 100 launches
with alternating path order. Report the median batch's per-call wall time,
including host dispatch and final device completion. No graph capture,
cache eviction, reconstruction, autotuning or checkpoint loading is timed.
When upstream declines GEMV, report only the packed GEMM fallback. This is
a bounded operator diagnostic; no model-speed or full U7d completion claim
follows from it. Any greater-than-10% loss of the newly admitted selected
GEMV against GEMM is investigated before broad qualification.

Build the named target with `mise run build -- spark-native --locked
--target llmp_exl3_rate_screen`; run
`build/spark-native/benchmarks/llmp_exl3_rate_screen` on an otherwise idle
Spark under the installed job supervisor. Raw logs stay outside Git; the
result table and verified build/source provenance accompany this report.

## Results — spark-b, 2026-10-30

Native focused build passed. The 75 EXL3 tests excluding `models|timing`
passed in 16.07 s; all four `Exl3Trellis` model-labelled tests passed in
8.13 s, with no skips, including the existing fixture controls. These are
focused slice checks. After expanding the low-bit tile/configuration
coverage, the unmapped-granule and 257-row prefill controls passed in
4.03 s, and the independent CPU-oracle products passed in 2.32 s.
The final integrated shared/affected-model union is owned by the main
integration task.

All 27 operator-screen cases completed. Times below are microseconds per
call, listed in row-count order **1 / 4 / 8**. A dash is an upstream-policy
GEMV refusal with a working packed GEMM fallback.

| Rate | K x N | Packed GEMM | GEMV |
| --- | --- | --- | --- |
| 2 | 256 x 384 | 17.89 / 18.45 / 18.47 | 6.07 / 8.22 / 8.22 |
| 2 | 1536 x 2304 | 14.38 / 14.38 / 14.38 | 12.32 / 12.32 / 12.41 |
| 2 | 4096 x 12288 | 108.62 / 108.71 / 112.26 | 47.17 / 49.38 / 49.34 |
| 3 | 256 x 384 | 18.45 / 18.45 / 19.75 | 6.16 / 8.23 / 8.23 |
| 3 | 1536 x 2304 | 17.67 / 15.34 / 16.40 | 12.29 / 12.83 / 14.37 |
| 3 | 4096 x 12288 | 119.88 / 120.69 / 115.73 | — / — / — |
| 4 | 256 x 384 | 18.45 / 20.31 / 19.32 | 6.17 / 8.21 / 8.23 |
| 4 | 1536 x 2304 | 16.30 / 14.38 / 17.10 | 12.78 / 12.33 / 12.33 |
| 4 | 4096 x 12288 | 119.47 / 119.29 / 116.37 | 55.67 / 58.63 / 60.94 |

Every newly eligible GEMV was faster than the occupancy-derived packed
GEMM in this screen: K2 by 1.16–2.95 times and K3 by 1.14–3.00 times.
Maximum relative output L2 difference, including the K4 control, was
0.0003097 against the fixed 0.00390625 bound. This supports the existing
upstream GEMV policy for these operators; it does not measure a new model
or close the separate EXL3 prefill-speed gap.

[Machine-readable aggregates](results.json) retain each selected shape/grid,
case, timing and numerical difference. The run used NVIDIA GB10 sm_121,
48 SMs, Ubuntu 24.04.5, NVIDIA driver 580.178.04, CUDA runtime API
13040 / driver API 13000, SDK
`aarch64-8486b6bf58a61039`, and locked MIT/core EXL3 tree
`2f3988126e0da6ff8e2faaa8f5df484e26ec898baad29fb32dd2295eaeb1f3a4`.
The aggregate records the source lock at measurement and the harness hash.
A later wording correction describes the existing production runtime linkage
in the source lock’s license obligations; it changes neither dependency bytes
nor licensing terms. Local source base
was `974ab31c` plus this slice; spark-b's warm checkout retains older Git
metadata, so its receipt's dirty `61f8426f` is not the source identity.
Raw job logs remain outside Git under the host's installed supervisor.
