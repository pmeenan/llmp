<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D128 quantized attention results

Measured 2026-10-30 on `spark` (NVIDIA GB10, Ubuntu 24.04.5, kernel
`7.0.0-1019-nvidia`, driver `580.178.04`), `spark-native` SDK
`aarch64-8486b6bf58a61039`, CUDA runtime 13.4 (reported 13040). Source base
`974ab31c` plus this slice; GGML prepared tree
`77e2273cefc7338244f3d30e519dd340b09ac999f3e758cecd8309c7e9838ada`.
The remote warm checkout has its own historical Git metadata; that receipt’s
Git version does not identify the synchronized candidate. Source identities
come from the isolated worktree, locked dependency tree and this benchmark.

The [predeclared protocol](README.md#bounded-screen-protocol) completed in
11 seconds under exclusive job `u7d-kv128-screen`. Each captured output was
finite and bit-identical to the direct upstream call for that encoding.
No timing sample or raw trace is required to interpret this aggregate.

| Encoding | Query rows | Native median µs | Upstream bookend mean µs | Native / upstream | KV bytes | Scratch bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| f16 | 1 | 7.750 | 7.780 | 0.9962 | 1310720 | 72960 |
| q8_0 | 1 | 8.927 | 8.507 | 1.0494 | 696320 | 43776 |
| q4_0 | 1 | 9.127 | 8.593 | 1.0621 | 368640 | 43776 |
| f16 | 33 | 91.636 | 91.694 | 0.9994 | 1310720 | 480512 |
| q8_0 | 33 | 115.098 | 117.810 | 0.9770 | 696320 | 480512 |
| q4_0 | 33 | 120.601 | 120.392 | 1.0017 | 368640 | 480512 |
| f16 | 1025 | 2051.574 | 2051.722 | 0.9999 | 1310720 | 14926336 |
| q8_0 | 1025 | 2543.587 | 2540.501 | 1.0012 | 696320 | 14926336 |
| q4_0 | 1025 | 2595.303 | 2591.716 | 1.0014 | 368640 | 14926336 |

KV bytes are encoded K/V payload sizes; scratch bytes are required workspace.
The benchmark allocates 16 MiB of workspace per case. Allocator rounding and
other allocations are outside these columns.

All native/upstream ratios are below the 1.10 investigation threshold.
Each measured median uses five samples of 64 captured attention calls.
GPU event timing excludes host validation and graph capture. At 1,025 rows
the graph has 24 nodes (eight attention calls, each including mask pre-pass
and combine); other shapes have 16 nodes.

Q8_0 uses 53.125% of F16 cache bytes and Q4_0 28.125%. Both quantized
encodings are slower than the F16 **vector** control in this small screen.
The F16 tensor-core prefill path is not measured. Different encodings change
numerical results; this is not an equal-quality or end-to-end speed claim.

## Correctness and scope

The native targeted build and all 27 focused controls passed on Spark
(`u7d-kv128-bounds`, no skips). D128 GPU attention was compared with the
independent CPU reference over the same quantized bytes, retaining the
existing 5e-4 NMSE limit:

| Encoding | Minimum NMSE | Maximum NMSE |
| --- | ---: | ---: |
| Q8_0 | 2.833e-5 | 3.094e-5 |
| Q4_0 | 1.786e-4 | 2.693e-4 |

The cases cover GQA1/2/7, decode and rows2/33/1,025 prefill, positive D128
softcap, causal masks and interleaved whole-head cache blocks. Component
reference controls exercise rings and multiple owners. Synthetic lowering
uses D128/GQA7 ragged histories and verifies per-owner quantized primitives
and Q8 persistent state when F16 owner fusion cannot apply.

Allocation-free descriptor tests preserve the existing byte/element limits:
a query larger than 512 MiB remains eligible, broadcast queries permit
outputs just below the output limit, and excessive output or query spans
refuse. A shape that passes operand validation but exceeds the pinned
launch grid’s tail-product bound refuses at capability selection.

The public mode remains per-alias `q8_0`, off by default; Q4_0 is a kernel
capability only. No model artifact changes, model-quality qualification,
serving benchmark, discrete-GPU run or all-model regression is claimed.
The main integration owns the merged shared and affected-model check set.
