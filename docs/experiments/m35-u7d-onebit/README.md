<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# U7d packed Q1_0 / IQ1_M operator result

2026-10-30, isolated candidate based on `53299cc0`: native Spark B build,
70 focused tests and the single authorized informational screen pass. The
[frozen protocol](PROTOCOL.md) bounds were unchanged. This qualifies packed
operator coverage, not a checkpoint, model quality, competitive end-to-end
speed, or a measured dispatch ranking. Main's integrated gate also passes
(see below).

## What is covered

Shared Q1_0 and IQ1_M on-chip decoders feed vector, same-format GLU,
F32 matrix, grouped experts and row gathering. Ordinary native GGML tensor
bindings carry exact storage identities into these selected operations.
Q1_0 retains the existing F16 MMA path within its documented input contract;
large-range controls use F32. IQ1_M declares no F16 MMA path and uses F32
for grouped tiles too. Neither encoding enters GGML's MMQ whitelist. Expanded
weight scratch is zero; routing descriptors and benchmark setup allocations
are separate. Transient prefill expansion and BF16 MMA remain follow-ups.

The independent whole review caught missing native selected storage identities
and fixed them before execution. Native validation then caught a separate
shared grouped-binding defect: it required GGML MMQ over-read padding from
`PartExtent::readable`, although these decoders only consume `bytes`. The fix
uses actual consumed intervals for extents, pitches and alias checks. Native
single- and multi-expert regressions cover exact packed storage and refusal
of missing bytes. Independent narrow review verified every decoder's loads,
including tile edges and scale-atom layout padding, and retained the existing
atomic validation and alias checks.

## Correctness and checks

All jobs used the installed Spark supervisor with positive waits and a
600-second limit. Native build and functional checks used shared holds;
timing used an exclusive hold after the artifact-copy hold was released.
The executed build targets were:

```
decode_gpu_test decode_selected_products_test decode_selected_rows_test
decode_selected_grouped_test decode_test grouped_binding_test llmp_decode_templates
```

The final focused CTest selection was exactly
`-LE 'models|timing' -R 'DecodeGpuTest|DecodeSelected|DecodeGeometryTest|GroupedBindingTest' --output-on-failure`:
**70/70 pass, no skips**, 39 GPU and 31 unit cases, 18.44 seconds elapsed.
It covers exhaustive IQ grids/local scales/shift nibbles, global-scale fields
and exceptional codes, Q1 byte patterns, large finite F32 values, tails,
rows, batched pitches, grouped routing, capture/replay, native combined-registry
execution, zero product scratch and capability/refusal controls. The oracle
is the separately compiled pinned GGML CPU decoder, with F64 product sums.

Retained failure history:

- The first native build failed on three signedness warnings in new fixtures
  and benchmark offsets. Explicit unsigned conversions fixed them; decoder
  arithmetic and bounds were unchanged. The repaired build passed.
- The first focused run passed 61/62, including all 39 GPU tests. The new
  canonical native grouped test exposed the padding defect above. A diagnostic
  rerun retained its error detail; after the reviewed fix, the build passed
  in 13 seconds and all 70 focused cases passed.
- The scoped header audit used the repository's canonical pinned SDK REUSE
  command, but Spark B's SDK has no installed `reuse` module. The wrapper first
  reported missing JSON; the retained diagnostic stderr identifies
  `ImportError: No module named reuse`. No alternative version was installed.
  This is an unexecuted license/header check, not a passing REUSE result.
  Main runs its installed pinned REUSE on the merged source under hostlock.

Scoped portability boundaries passed (13 files, zero problems), source-lock
selection passed, and local changed-file formatting and diff whitespace checks
passed. Source sync excluded `.git`, `/build`, `.env` and `.env.*`; all 3035
candidate files matched the checksum manifest on B. No build directories were
copied. Spark A stayed reserved for the independent MX experiment; no second
Spark challenge, CPU-only build, full shared suite or model test is claimed
here. Those broader checks follow the integrated-slice/milestone cadence.

## Informational production-operator screen

Only this command ran, once, after correctness and independent review:

```
build/spark-native/benchmarks/llmp_decode_templates --case onebit_rect --rows 16 --reps 8 --batches 5
```

GB10, SM121, 48 SMs; NVIDIA driver 580.178.04 (CUDA driver API 13000),
CUDA runtime 13040. K768, N384, 16 input rows; eight packed copies, eight
repetitions per batch, five alternating forward/reverse batches. Actual
production vector/FMA/MMA launchers passed sampled pinned-CPU/F64 oracle checks
before timing. No L2-miss or streaming-bandwidth claim is made.

| Executed implementation | Median µs | Min µs | Max µs |
| --- | ---: | ---: | ---: |
| `llmp.decode.vector.q1_0.ggml_blocks` | 10.56 | 10.43 | 10.68 |
| `llmp.decode.matrix_fma.q1_0.ggml_blocks` | 32.29 | 32.18 | 32.31 |
| `llmp.decode.matrix.q1_0.ggml_blocks` | 12.32 | 12.30 | 12.46 |
| `llmp.decode.vector.iq1_m.ggml_blocks` | 11.29 | 11.23 | 11.46 |
| `llmp.decode.matrix_fma.iq1_m.ggml_blocks` | 37.18 | 37.16 | 37.38 |

Per-copy packed bytes: Q1_0 41,472; IQ1_M 64,512. Expanded weight bytes: zero.
The cumulative benchmark harness reported 537,276,416 and 537,866,240 allocated
bytes respectively, including its shared setup; these are not decoder scratch.
Device used/total was 113,020,096,512 / 130,661,203,968 bytes, a host-wide snapshot
rather than a process allocation estimate. No additional shapes or models ran.

## Provenance and handoff

- SDK `aarch64-8486b6bf58a61039`, `spark-native`, RelWithDebInfo,
  `aarch64-linux-gnu`, CUDA `121a-real`, no sanitizer.
- GGML pin `d81235049384534c167caea52b85a694f6103d14`, prepared tree
  `77e2273cefc7338244f3d30e519dd340b09ac999f3e758cecd8309c7e9838ada`,
  unmodified and without override. The new source carries MIT AND Apache-2.0
  attribution and uses the pinned table; the lock records its source use.
- Executed decode-module digest:
  `9dde801b14e10bb36b4bde05ab4ff1a3379f4bb225b9b6acb538eca7b1ed6fbb`.
- Reviewed source/test/benchmark/lock delta SHA-256:
  `951d15a6bc59ff395fa6a5790f0edc37cdfd0f63f7d41cf3139f09ee69eee21d`.
- Executed 3035-file source-manifest SHA-256:
  `1a9a047dd292f0eb903120c00d9a1f24b37d0f4a03d5ce631d1d16ef6a951464`.
  This covers the candidate before this results-only documentation update.
- Benchmark binary SHA-256:
  `506133f5efed4154aed26fd53d4cc79def821277c8816d9e14e3a902d3770e9e`.
- Build receipt SHA-256:
  `1d2d6cd8673e2fcfb2db15ec401fcff1243301939619a64841f23915b8fbee96`.
  Its Git label is B's deliberately unsynced warm-tree metadata
  `61f8426f7e2f45931d91645b016069e13f6f2236.dirty`; the manifest and module
  hashes, not that label, identify the executed candidate.

Raw logs, binary hashes, recipes, failure receipts and successful receipts are
retained outside Git at `/tmp/llmp-iq1-packed-review-7rjc5l8r/receipts` on the
workstation (recipes/manifests in its parent directory). Successful job names:
`iq1-packed-native-grouped-fix`, `iq1-packed-focused-grouped-fix`,
`iq1-packed-onebit-rect`, `iq1-packed-portability`. B was released after the
installed supervisor reported no holds, waiters or GPU compute processes.
The main working tree remained untouched; no subagent commit was made.

## Main integration checks

Main merged the reviewed candidate with the held MXFP8 layout source. Two
inventory assertions were reconciled to retain the extra MXFP8 mixed GLU
and omit IQ1_M's unsupported MMA entry; production logic merged unchanged.
Under the workstation's shared host lock, changed-source formatting,
pinned REUSE/header checks (2,666 files), portability boundaries (745 files),
and all eight freshly rebuilt CPU decode-geometry/tensor cases pass. This
also completes the license/header check unavailable in Spark B's SDK.
Main's complete native builds pass on both Sparks. The merged shared set
covers all 4,060 identities: 4,059 passed initially; an old negative HC test
passed a newly refused null construction to its allocation helper and crashed.
The fixture now checks early refusal and a forged descriptor separately;
all 22 tests in its affected binary pass, including that identity. No
production change was needed for this repair. The original failure is retained.

The exact affected-model union passes 80/80 without skips: 40 Qwen3.8 cases
on A, and 35 DeepSeek/DSpark plus five Gemma 26B-A4B GGUF cases on B.
Both hosts match the 54-file integrated source manifest SHA-256
`1f9ece2d323df2f58704d84d1a3dd2a6a80887faa44a74d0626845b53cb9526d`.
The exact-80 XML audit SHA-256 is
`0260ac0f028f192a9aba76703c2b41c9f0fae4c66c7b84d7478af81eb0b7a6e9`.
Raw receipts and audits are outside Git under
`/tmp/llmp-m35-orchestrator-W5cvJM/`. These integrated regressions add no
IQ1_M checkpoint, quality or competitive-speed qualification.
