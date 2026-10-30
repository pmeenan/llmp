<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# F32 HC norm and fold: U7a bounded result

HC F32 norm and norm-plus-sigmoid fold now admit positive dimensions within
checked signed byte products. The norm writes F32 or BF16, and the fold keeps
F32 output. Short rows use GGML's 256-thread RMS reduction; other rows use
1,024 threads. Generic launches cap their physical grid and use wide grid-stride
indices. Folding keeps eight scales per block and processes every logical
stream in order, materializing F32 partial sums in the output and applying the
stream reciprocal once. No extra workspace is allocated. The fold's IR stream
parameter remains U32; that representation and actual storage bounds govern
admission, not a model dimension.

The existing `RowScale`, `HcNormKernel` and `HcMixKernel` source bodies are
byte-identical to the baseline. Shapes that fit their original signed column
increments, eight-scale working set and physical grid use the same launch
dimensions. All other admitted shapes have an actual generic implementation.
Capability, constructor and native validation share the storage predicate.
Finite nonnegative epsilon is carried unchanged; invalid storage, layouts and
parameters are refused before launch.

HC preparation, Sinkhorn HC, family-named identities and the other U7a
kernels remain open. This closes only the F32 norm/fold kernel limits.

## Registered regression screen

All 15 A/B/A triplets pass the prospective 1.10 candidate/baseline ceiling
and 10% maximum baseline movement, defined as
`abs(A2 - A1) / mean(A1, A2)`. Each process median uses seven samples
after four warmups. All nine output hashes per case match. No failed timing
run was discarded or repeated.

| Operator | Rows | A bookends median ns | B median ns | Median B / mean A | Triplet ratio range | Max A movement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F32 norm | 1 | 2167.103 | 2161.436 | 0.997385 | 0.993191–1.007415 | 0.738% |
| F32 norm | 33 | 6204.542 | 6142.727 | 0.990037 | 0.966221–1.009022 | 5.472% |
| BF16 norm | 1 | 2151.097 | 2159.473 | 1.003540 | 0.996279–1.007590 | 0.831% |
| F32 norm + fold | 1 | 5551.837 | 5582.025 | 1.007332 | 0.996359–1.019498 | 0.639% |
| F32 norm + fold | 33 | 6129.310 | 6220.119 | 1.014815 | 0.956568–1.021880 | 3.767% |

This qualifies the captured-kernel current-shape regression screen, not a
speedup, whole-model latency, model quality or memory-pressure result. The
33-row cases have appreciable within-screen movement, retained in the ranges.
The new shapes have correctness evidence, not a measured throughput claim.

## Correctness

Ten focused tests pass on `spark-b` without skips. The F32 norm and fold
compare bit-for-bit with ordinary GGML RMS/MUL/SIGMOID/ordered ADD/SCALE and
against FP64 math under the existing 1e-7 NMSE bound. BF16 norm output equals
the F32 result rounded to nearest even. The table covers widths
1/31/33/255/256/257/1023/1024/1025/2560/4097, streams 1/2/3/4/8/9/17,
rows 1/2/3/7/33, zero (including negative zero) and nondefault finite epsilon.
The existing current-shape tests were parameterized, rather than replaced by
separate weaker controls.

Separate GPU cases execute beyond 65,535 logical stream rows and beyond
65,535 folded token rows, with intact output canaries. Capability and native
checks cover dimensions beyond I32, zero/overflowed byte products,
nonfinite/negative epsilon, a prepared-fold request, wrong weight/gate shape,
noncanonical strides, wrapped addresses, misalignment, aliases and extra
operands. Invalid constructor dimensions return before unsafe multiplication.
Existing plan-selection and scaled-SiLU controls also pass.

The baseline collector builds natively in `u7a-hcnorm-baseline` (86 s).
Candidate native targets are `llmp_hc_reduce_bench`, `qwen38_fused_test` and
`ggml_lower_qwen38_test`. Initial builds caught signedness warnings, which were
fixed before the final build. `u7a-hcnorm-candidate3` completes that build;
its test step used the host CTest and failed before executing tests because it
could not read the SDK's test-discovery files. `u7a-hcnorm-checks` then runs the
SDK CTest and passes all ten tests in 4.44 s. These build/tool invocation
failures were not numerical failures or timing attempts.

The integration owner runs the combined shared suite and affected Qwen
correctness once on merged sources. No builder full suite, full model timing,
workstation GPU test or nsys run was performed. The unchanged current-shape
kernel arithmetic does not require a fresh broad legacy-model timing ladder.

## Post-screen eligibility correction

Whole-diff review found that the shape predicate ignored known physical
strides and view offsets, even though native `CheckDense` requires canonical
strides on every axis. The correction reuses `NativePacked` and
`KnownAligned`, including dead axes and outputs, and requires dense output
layout. Unknown descriptor facts remain admissible for hypothetical queries;
canonical aligned packed views remain supported. A new capability table covers
padded live and dead strides, misaligned offsets/root guarantees, non-dense
layouts and legal packed views for F32/BF16 norm and F32 fold.

This host-only correction follows the ten-test and timing runs above. The
integration owner verifies the added capability test and reruns focused HC
checks on the merged tree. CUDA kernels and collector are unchanged, so the
measured module/registry hashes below remain historical screen identities;
the correction does not claim a new screen under a different digest.

## Provenance

Host `spark-b` (`spark-56f5`), NVIDIA GB10, driver 580.178.04, CUDA runtime
13040; `spark-native` RelWithDebInfo, SDK `aarch64-8486b6bf58a61039`, explicit
sm_121. Both arms use the same pinned source lock and prepared dependencies.
GGML's prepared source tree is
`77e2273cefc7338244f3d30e519dd340b09ac999f3e758cecd8309c7e9838ada`.

Baseline source is `d3277d79b9e7726b8933e9834b04f67ff2c7a28a` plus the
extended collector. Source synchronization used checksums without preserved
timestamps into the warm build tree; a candidate checksum dry-run reported
no source differences. The warm remote Git HEAD is not the source identity.

Both arms' collector SHA-256:
`0b41c1f1e2f2b2450db16cf99b490c9fa4e699c475b75588bfa02eb0765e6504`.
Baseline executable SHA-256:
`52d80ce63ff1addf709d3c9f715b522c8b211dc29789050b2eeb906b684b4555`.
Candidate executable SHA-256:
`273e4763936e3918a429de7fb46b940cad2a1879520ff0deb262803e037b7c6d`.
Candidate compiler-owned GGML module digest:
`a48a69733fda91b88c97df186a92bbbde34b61c3cb67b2a67c29066b6a454533`.
The unchanged original norm/fold kernel source region's SHA-256 is
`ecd82684df5def89e8b4100f313e11b77874310b33eb70eb6e9300ac0f57df56`.

Exclusive supervised job `u7a-hcnorm-screen` completed 45/45 processes on
2026-10-30, 18:42:26–18:43:28 UTC. The supervisor's local display is EDT
(UTC−04:00); receipt end epoch 1793385808.526 confirms the UTC end. Every job
was positively waited through the installed supervisor. Spark B was verified
free and released immediately after the screen. Raw JSON, saved executables
and job receipts remain outside Git under `/tmp/llmp-u7a-hc-norm` and
`~/.local/share/llmp/jobs` on Spark B; local copies are under the same scratch
path. The aggregates above are self-contained and do not require a raw bundle.

## Main's merged adoption checks (2026-10-30)

Both Sparks build the integrated candidate natively. Main audited all
4,038 unique shared checks on Spark A (3,551 CPU and 487 GPU), then the
85 affected model checks: 50 EXL3/Qwen2/dense/serving checks and 35 Qwen3.8
checks in three bounded batches. All pass, with exact inventory coverage,
no failures or skips, and positive installed job waits. This is the shared
and touched-model union, not an all-model milestone sweep.

The snapshot also contains the 3inst changes and the unadopted MXFP8 import
layout. Its 83-file non-document source manifest is retained in
[the merged validation receipt](../m35-exl3-3inst/results.json), with
manifest-file SHA-256
`02104af7d1b789688703cdebee0a767ca458ec7892eca4425464e84d349d3e15`.
The Qwen3.8 batch XML hashes are
`8c04324e7acd4080dbe59e8eaa772ee6df170f9cd4130ab376167c2d634e4962`,
`1581e8e2ba1dab79f30d1414ef79e8b34c9c7501b732cf13c14e44c4c56a28f5`,
and `18037c9c65be3cc2e402cdcf53288368db2c261622ef5ab4c04ff37d4d979cc4`.
Raw XML/logs remain outside Git for milestone cleanup.

Local checks pass for formatting, portability, 16 Python boundary controls,
and the 2,654-file REUSE/header scan. The focused CPU guard passes 327 cases
from nine rebuilt targets; another 94 checks executed from existing binaries
are excluded from that fresh-validation count. Independent whole-change
review and challenge are clean, including the known-storage fallback fix.
No full CPU preset build or whole-model speed qualification is claimed.
The MXFP8 operator performance rejection remains separate and unresolved.
