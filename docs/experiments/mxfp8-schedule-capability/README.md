<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MXFP8 vector schedule selection by capability

## Screen declared before measurement (2026-10-30)

Replace the narrow GEMV launcher's K=2560 and N=48/512/640 selector with
named implementations of the existing one/two/four-row, four-warp schedules.
They admit every valid narrow product; preference, not eligibility, uses the
GB10's queried SM count and the number of output CTAs. Other devices and
unknown SM counts retain the original schedule. Explicit measured ranks take
precedence. The existing one-column and 9–16-column paths remain unchanged.

Candidate policy v1: for multiple columns, N <= 4*SMs prefers one row/warp;
otherwise N <= 16*SMs prefers two rows/warp at columns 3/4 and four rows/warp
at columns 5/7. All remaining shapes prefer the original schedule. K never
selects a schedule. These are hypotheses about occupancy and register reuse,
not correctness restrictions or an assertion of speed on every shape.

Use `llmp_qwen38_mxfp8_tune --selected-only on` to compare the selected
registry implementation to the frozen pre-U7a schedule in the existing
benchmark's owned arithmetic copy. Every output must match bit for bit and
repeat exactly with no nonfinite outputs, including padded input columns.
The benchmark binds the selected implementation, so the name and dispatched
schedule are checked together. It reports CUDA graph/event median times,
three batches per arm, legacy/selected/legacy bookends, over rotating weights
with an approximately 256 MiB working set (existing benchmark bounds apply).

The first screen covers `(columns,N,K)` (the unchanged C1 tuple was added
before the first timing run, to check compatibility of its carried rank):

- unchanged measured-rank control `(1,10240,2560)`;
- old selected controls `(3,48,2560)`, `(4,512,2560)`, `(5,640,2560)`;
- non-reference/tail and class boundaries `(3,47,640)`, `(4,192,6144)`,
  `(4,193,640)`, `(5,384,6144)`, `(7,768,640)`, `(3,769,6144)`;
- unchanged column classes `(2,512,2560)`, `(6,640,2560)`, `(8,640,2560)`.

Use 1,024 requested repetitions per arm. Adoption requires each selected
median <= 1.10 times the mean legacy bookends and each legacy bookend movement
<= 10%. An unstable comparison is inconclusive; repeat it once in a fresh
exclusive job, reporting both. A stable failure rejects that proposed
preference class; redesign and register a new class before testing it again.
No whole-model speed claim follows from this operator screen. Affected Qwen
native model controls cover finite/repeatable output and saved recurrence;
main runs the final shared and affected-area union on merged source.

Correctness also exercises all three named schedules, columns 1–8,
K/N `(2560,48/512/640)`, `(32,5)`, `(640,193)`, `(6144,769)`, with twelve
F32 elements of input pitch padding, against the original lone-column result.
Registry tests cover the class boundaries, unknown device facts, explicit
rank overrides, physical bound refusals and distinct plan identities.

## Comparator correction registered before the second screen

The first screen passed every bit/repeat check but exceeded the latency bound
at two already-selected or unchanged schedules: C5/N640/K2560 was 10.54% slower,
and unchanged C2/N512/K2560 was 16.51% slower than the separately compiled
arithmetic copy. Neither case changes its schedule in this proposal. That
comparison does not isolate dispatch policy: production and benchmark-copy
code generation differ: `cuobjdump --dump-resource-usage` reports C2/R4/W8
at 91 registers in the copy versus 99 in production, and C5/R4/W4 at
162 versus 165 (both with zero stack/local bytes). Retain these observations; do not treat the new class
policy as qualified by that screen. No production policy changes follow.

The corrected comparator explicitly invokes the frozen old schedule through
the production launcher, whose device kernel body is unchanged by this slice.
Both arms now instantiate the same kernel when the schedule is unchanged.
Repeat all thirteen cases with the same repetitions, padding, bookends and
10% limits. This checks schedule selection, not differences between compilation
units or a whole old/new binary build. The old arithmetic copy remains the
separate correctness/schedule-sweep diagnostic.

## Results

The corrected thirteen-case screen passed the declared bounds with zero bit,
repeat or nonfinite differences. Ratios span 0.4650–1.0613; maximum legacy
bookend movement is 9.09%. The slowest relative case is the newly covered
C7/N768/K640 class, 6.13% above its original schedule, within the declared
coarse 10% bound. The original selected schedules and the measured C1 tuple
remain selected. This qualifies the bounded schedule-policy transfer, not
whole-model speed or every possible shape.

| C/N/K | Legacy before µs | Selected µs | Legacy after µs | Ratio | Bookend movement |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1/10240/2560 | 117.600 | 116.873 | 117.157 | 0.9957 | 0.38% |
| 3/48/2560 | 3.746 | 3.918 | 3.895 | 1.0257 | 3.90% |
| 4/512/2560 | 8.973 | 8.998 | 8.985 | 1.0022 | 0.13% |
| 5/640/2560 | 11.152 | 11.148 | 11.124 | 1.0009 | 0.25% |
| 3/47/640 | 3.099 | 1.687 | 2.829 | 0.5693 | 9.09% |
| 4/192/6144 | 26.410 | 12.452 | 27.153 | 0.4650 | 2.78% |
| 4/193/640 | 4.057 | 2.440 | 4.057 | 0.6014 | 0.01% |
| 5/384/6144 | 21.295 | 19.419 | 20.627 | 0.9264 | 3.19% |
| 7/768/640 | 5.718 | 5.908 | 5.416 | 1.0613 | 5.43% |
| 3/769/6144 | 25.734 | 25.597 | 25.642 | 0.9965 | 0.36% |
| 2/512/2560 | 8.901 | 8.912 | 8.909 | 1.0007 | 0.09% |
| 6/640/2560 | 11.860 | 11.121 | 11.127 | 0.9676 | 6.37% |
| 8/640/2560 | 12.778 | 12.750 | 12.758 | 0.9986 | 0.16% |

The new implementation names end in `r1_w4`, `r2_w4` and `r4_w4`; the original
name retains its original narrow schedule and existing 9–16-column dispatch.
All three alternatives admit 1–8 columns within their storage and grid bounds;
default preference is separate from admission. Unknown SM counts and other devices
use the original preference. Explicit caller/device measured ranks remain
first, and each selected schedule has its own implementation and plan identity.
The original exact C1/K2560/N10240 rank retains its historical
[decode ladder evidence](../decode-ladder-r6.md): its compatible version is
carried to 2 because only the default multi-column routing changed. This is
not relabeled as a new measurement.

Physical and capability admission reserve the signed grid-rounding padding of
the concrete schedule: default C1 adds 7, C2–4 adds 31, C5–8 adds 15; named
R1/R2/R4 add 3/7/15 respectively. Wide C9–16 adds 3 below N256, 15 below
N4096, and 31 otherwise. These are `warps * rows_per_warp - 1`, matching the
launchers. There is no model-width gate.

## Verification and provenance

The focused native build and 25 execution, 18 selected-row and five MXFP8 GPU
tests pass on `spark-b`, with no skips. The GPU test checks every named narrow
schedule for columns 1–8, the six K/N cases listed above and padded inputs;
its bound controls reject invalid widths, misalignment, unknown schedules and
wide columns sent to a narrow schedule. Real-registry tests preserve the
unchanged C1 measured rank and reject stale versions. All six `ComponentRunnerQwen38Gpu` CTest entries pass (twelve parameter cases,
both ModelOpt and GGUF, zero skips): finite/repeatable steps, saved recurrence,
zero/one/two accepted rows, and invalid arguments. The exclusive model run
completed in 234.87 seconds. The published store is
`~/.local/share/llmp/u2-v1-artifacts`; the ModelOpt target ID is
`02354af162f30b6ec6a117d5311da7d642c5be3128867750be55eeb7b6cd38b9`,
and the GGUF target ID is
`b31c469e0fc129765fa91ce541cc1639661aa9bcb1ee5b885b8ffc33b6cc21c8`.
Main's integration with the companion prompt-publication spike passes both
Spark native builds, 4,024 unique shared checks, 160 focused CPU checks and
125 selected model entries across both Sparks, without skips. Two stale
fixtures were corrected and rerun: versioned rank identity and joined-MTP
setup-class prepayment. Formatting, boundaries and the 2,646-file REUSE/header
check pass; the milestone records the bounded check partition.

The corrected exclusive screen is job `m35-mxfp8-screen2`, 2026-10-30
17:42:09–17:42:12 UTC (Spark log 13:42:09–13:42:12 EDT), on `spark-b` / `spark-56f5`, NVIDIA GB10, 48 SMs,
24 MiB L2, Ubuntu 24.04.5, NVIDIA 580.178.04, pinned SDK
`aarch64-8486b6bf58a61039`, `spark-native` RelWithDebInfo. Input columns have
12 floats of padding; requested repetitions are 1,024, with three captured
batches per median and 20 ms warmup per arm. Actual graph batches round up
to cover every rotating weight bank. Working sets span 31,764,480–272,853,504
bytes, all above measured L2; the benchmark's 1,024-bank bound reduces the
smallest shapes below the nominal 256 MiB target.

Base: `974ab31c`. The pre-U7a and current production narrow GEMV device bodies
are byte-identical. The hashed UTF-8 slice starts at the first
`template <int kColumns, int kRows, int kWarps>` and ends just before
`// Mxfp8Gemv's wide form`, including the intervening trailing newlines:
SHA-256
`79165fc8fe9921582cebf1f2a52a417a6521875934285a8ae9cb45d096943984`.
The timing-run manifest of changed source/test/benchmark files, each line
SHA-256 and repository-relative path in lexical order, hashes to
`a68bcf61bb4c8dad8213f78262f35be831cb4352216d43d6a33a57c1a1ceb6f7`.
The warm build's Git version string is not used as source identity.

A later boundary review found that the initial shared `INT32_MAX - 31`
admission unnecessarily refused valid descriptors for smaller schedules.
The source now uses the schedule-specific padding described above, with a
metadata-only CPU test covering each exact last legal N and its next value,
plus the wide dispatch boundaries. Both host launch helpers now parenthesize
`N + (per_block - 1)` so the first addition does not overflow at the last legal
N before subtracting one. This post-timing change affects host admission,
constant-expression grouping and predicate identity; device kernels, launch
schedules and the benchmark are unchanged. The timing manifest above remains
the source at measurement, not the later source. The added boundary test passes in main's merged Spark shared set and focused
CPU checks; no further timing run is claimed.

SHA-256 receipts:

- Corrected benchmark executable: `7dba9fe1f7718b38de250c1510d0f7139b522699c41f2cc7e889381713619737`.
- Model CTest receipt: `76c44e1f78c3bcc4143ccba6c4aa2d3c4e416ca86eb4a8813931206f694f3fee`.
- Corrected raw screen: `5d0924ebf2c3e5023f0545a3bf5b47f1439402f32c18c5f4fe0c18b342a8aa96`.
- First copy-comparator benchmark executable: `bfcedab0d069c8041553087713c6978ab5899b5aec755a50817b4e33c009875d`.
- First raw screen: `723a5fe907e937ac18d3389aa3aee1289f0114d05ffab973f92baa7044c1375b`.
- Resource-usage comparison: `bedb8f64c539a85b2198e22b99b13198f93e2befa5249bb1b2c677047b70d6e0`.

Raw output and the source manifest remain external at
`spark-b:~/scratch/m35-mxfp8-schedule/`. Reproduce a representative pair with:

```sh
build/spark-native/benchmarks/llmp_qwen38_mxfp8_tune --selected-only on \
  --reps 1024 --padding 12 --shape 4,512,2560 --shape 4,193,640
```

The old copy-comparator failures remain above. An initial direct model-test
invocation also failed before loading because its working directory did not
provide `data/v1_frozen/v1-ids.json`; CTest supplies the required directory.
