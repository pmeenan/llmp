<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D5: CUDA 13.5 and cuBLAS 13.10 (2026-11-12)

The SDK moves from CUDA Toolkit 13.4.2 (NVCC 13.4.92, CCCL 3.4.3) and
cuBLAS 13.8.0.4 to Toolkit 13.5.0 (NVCC and cudart 13.5.37, CCCL 3.5.0) and
cuBLAS 13.10.0.20 (D-131). Kernel sources are unchanged; only the compiler,
the CCCL headers and cuBLAS change.

## Versions and provenance

| Component | Package (Ubuntu 24.04, x86_64 and sbsa) | Version |
| --- | --- | --- |
| NVCC, CRT, libNVVM, libnvptxcompiler, cudart, driver link stub | `cuda-nvcc-13-5`, `cuda-crt-13-5`, `libnvvm-13-5`, `libnvptxcompiler-13-5`, `cuda-cudart{,-dev}-13-5`, `cuda-driver-dev-13-5` | 13.5.37-1 |
| CCCL 3.5.0 | `cccl-13-5` | 13.3.5.0.6-1 |
| cuBLAS, cuBLASLt | `libcublas{,-dev}-13-5` | 13.10.0.20-1 |

These are the newest 13.5 packages in NVIDIA's repository on 2026-11-12.
Both architectures' `InRelease` files (dated 2026-11-11) verify with `gpgv`
against NVIDIA's CUDA key `EB693B3035CD5710E231E123A4B469963BF863CC`, and
every package's SHA-256 and size come from the `Packages.gz` they sign
(`toolchains/artifacts.lock.json`). NVIDIA's CUDA 13.5 release notes give the
same versions. `cuda-cudart-dev-13-5` newly depends on
`cuda-culibos-dev-13-5`, which holds only `libculibos.a`; nothing links it, so
the SDK leaves it out. New SDK identities: `x86_64-983f7660271c56fd`,
`aarch64-983f7660271c56fd`.

## Driver floor

The release notes keep `>= 580` as the minor-version-compatibility floor of
every CUDA 13.x toolkit (13.5's own branch is R620, and the Linux toolkit no
longer bundles a driver since 13.4), so `CUDA_DRIVER_FLOOR` stays `580`. The
13.5 builds pass their GPU tests on the Sparks' 580.178.04 (CUDA 13.0 driver
API) and the workstation's 595.99.02. NVCC 13.5 still targets `sm_86` and
`sm_121`; Clang 22 is a supported host compiler on both architectures.

## Checks

| Check | Host, job | Result |
| --- | --- | --- |
| `doctor --deep` | spark (`d5-new-shared`); workstation | all checks passed, including the native and cross NVCC probes |
| `spark-native -LE 'models\|timing'` (includes the toolchain contracts) | spark, `d5-new-shared` | 4,716 of 4,717 passed (one diagnostic disabled by design, `MediaOpsGpuTest.TimingConv1dDirectAgainstDecomposition`); `Exl3KernelsGpuTest.RecordedKernelsUseTheRecordedRegisters` failed (below) and passes after its fix (`d5-exl3-rerun`, 87 of 87 `Exl3` tests) |
| `spark-native -L 'models\|timing'` | spark, `d5-new-models` | 390 of 394 passed; three opt-in skips (MLX publication half, two confined ModelOpt proofs); the four EXL3 lifecycle pins failed (below) |
| `native --gpu` | workstation under hostlock | 250 of 250 passed; 25 GB10-only tests skip on the RTX 3080 Ti |
| Review round: rebuild with the cuBLASLt fix, `GgmlPinnedLtGpuTest`, the EXL3 independent and fixed-teacher controls (6 of 6) | spark, `d5-review1` | all passed |
| PDL audit (`tools/pdl_audit.py`, RE-069), both runtimes | spark, `d5-review-pdl` (reviewer) | no memory access before a PDL wait in either; the 27 launch-without-wait warnings are identical in both |
| D-085 coarse speed | spark, `d5-requal-coarse` | PASS, worst +2.4% (below) |

**EXL3 register record.** NVCC 13.5 gives five shape-2 ExLlamaV3 GEMM
kernels other register counts (124 to 127, all at most 128, so a 512-thread
block still fits) than the P0 record's NVCC 13.4.92 counts. The test now
holds NVCC 13.5.37's counts.

**EXL3 frozen pins.** The four `SameImplementation{40G,45G,40O,45O}CheckpointSpillContinuation`
tests failed only their frozen digests (rows, final and checkpoint state);
their byte-exact uninterrupted/checkpoint/spill comparisons passed. The
digests move because NVCC 13.5 compiles the same kernels differently. Before
re-recording, both independent controls against same-format ExLlamaV3
v1.6.6 truth (`SameFormat{40,45}IndependentReferenceQuality`: 802 targets,
|mean NLL gap| at most 0.01, paired mean |d| at most 0.0056, max |d| at most
0.5 nats; [the D3a requalification](../m35-d3a-ggml-v090/exl3-requalification-20261109.md))
passed on the 13.5 build. The twelve digests were then recorded on spark
(`tests/unit/data/v1_frozen/qwen2_exl3.json`) and the suite rerun without
recording. No other frozen digest changed. On the 13.5 build the two
controls measure paired mean |d| 0.004585 and 0.004477 nats and max |d|
0.038183 and 0.037848 (4.0 and 4.5 bpw; D3a's 13.4 figures were 0.004233 and
0.004683, max 0.0656 and 0.0403).

What those controls cover: they run the production device-selected EXL3
products (`exl3.device.linear.gemm.row_tiles`) whatever their profile flag,
so neither the frozen G nor the frozen O profile's pinned products
(`exl3.pinned.40g.*`, `exl3.pinned.40o.*`), which the four lifecycle pins
hash, has a control against independent truth. An `optimized=false` copy of
the controls would run the same kernels and was not added. The profiles'
own fixed-teacher corpus controls pass (255 targets; total NLL 40G 271.2267,
40O 271.1995, 45G 273.6661, 45O 273.6524). This is the authority D3a's
re-pin used too.

## Coarse speed check

Pre-registered in [prereg-d5-speed.json](prereg-d5-speed.json) (amended to
D-085's coarse check before any run, SHA-256 `f6b652fe…`); record
[d5-coarse-speed.json](d5-coarse-speed.json). One primed ABBA block per row
(two runs per arm) on spark; ratio above 1 is slower.

| Row | Prefill C1 / C2 or C4 | Decode | Wall |
| --- | --- | --- | --- |
| Gemma 2 (C1/C2) | 0.994 / 0.990 | 1.002 / 1.007 | 0.998 / 0.999 |
| Gemma 3 (C1/C2) | 1.003 / 1.004 | 1.006 / 0.993 | 1.004 / 0.996 |
| Gemma 4 26B (C1/C4) | 0.991 / 1.002 | 1.001 / 0.992 | 0.996 / 0.996 |
| Gemma 4 31B (C1/C4) | 1.010 / 1.010 | 1.001 / 0.991 | 1.005 / 1.003 |
| DeepSeek V4 (C1/C2/C4) | 1.003 / 1.007 / 1.005 | 1.005 / 1.011 / 1.010 | 1.004 / 1.008 / 1.006 |
| Qwen3.8 NVFP4 (C1/C2/C4) | 1.024 / 1.006 / 1.008 | 1.006 / 0.998 / 1.012 | 1.016 / 1.005 / 1.011 |

No metric is more than 10% slower: the check passes. These rows were timed
before the review's fix below, on a new arm whose pinned cuBLASLt products
fell back to `cublasGemmEx`. Peak memory is within 0.08 GiB in every row.
Every Gemma 2 run, in both arms, records one cached prompt token at C1 and
C2, so the arms paid equal work.

**Review fix: the pinned cuBLASLt products** (`llmp.gemm.bf16_lt`,
`src/kernels/ggml/mul_mat_cublas.cu`). The GB10 pins were built only when
`cublasLtGetVersion()` was 130800 (cuBLAS 13.8), so under 13.10 every
Qwen-Image pinned product silently took `cublasGemmEx`: the same pixels,
less speed. The check now compares with the build's `CUBLAS_VERSION`, as
`cublas.cc` and `recon_gemm.cc` do, and `GgmlPinnedLtGpuTest` asserts on a
GB10 that every pin builds and passes `cublasLtMatmulAlgoCheck` under the
process's cuBLASLt, for BF16 and F32 output, within the lent workspace, so a
later cuBLAS bump cannot disable them unnoticed. Re-timed on the fixed arm
([addendum](prereg-d5-addendum.json), job `d5-review1`):

| Row | Ratio |
| --- | --- |
| Qwen-Image 1024² (generation_s) | 0.998 |
| Qwen3.8 NVFP4 prefill C1 / C2 / C4 | 0.999 / 0.997 / 1.004 |
| Qwen3.8 NVFP4 decode C1 / C2 / C4 | 0.990 / 0.993 / 1.010 |
| Qwen3.8 NVFP4 wall C1 / C2 / C4 | 0.995 / 0.995 / 1.007 |

Both image arms produce pixels `80774112…`, which is not `speed_gate.py`'s
stale default pin, so every image run, including both arms, records that as
a problem (plan.md's open "Image gate pin" item).

**The twelve pins under cuBLAS 13.10** (`llmp_qwen38_gemm_tune`, now
allowed up to 8,192 columns; BF16 in and out, 32 candidates; job
`d5-lt-tune`; rule in the addendum). Every pin is still among cuBLASLt's
heuristic candidates, still writes `cublasGemmEx`'s bits, and is within 1% of
the fastest bit-equal candidate (at most +0.6%), so none was re-tuned.
Times in ms (columns × outputs × inputs):

| Shape | cublasGemmEx | Pin | Fastest bit-equal | Bit-equal candidates |
| --- | --- | --- | --- | --- |
| 4096×4096×4096 | 1.5892 | 1.4706 | 1.4683 | 8 of 8 |
| 4096×12288×4096 | 4.2896 | 4.1469 | 4.1469 | 8 of 8 |
| 4096×4096×12288 | 4.5299 | 4.5264 | 4.5264 | 8 of 8 |
| 4121×4096×4096 | 1.6553 | 1.4954 | 1.4954 | 8 of 8 |
| 4121×12288×4096 | 4.3675 | 4.2174 | 4.2174 | 8 of 8 |
| 4121×4096×12288 | 4.5202 | 4.5292 | 4.5292 | 8 of 8 |
| 4096×4096×64 | 0.1966 | 0.1770 | 0.1759 | 8 of 8 |
| 4096×64×4096 | 0.1529 | 0.1528 | 0.1528 | 1 of 8 |
| 25×4096×4096 | 0.1522 | 0.1522 | 0.1522 | 1 of 8 |
| 39×4096×4096 | 0.1583 | 0.1520 | 0.1520 | 1 of 8 |
| 39×1024×4096 | 0.0407 | 0.0382 | 0.0382 | 2 of 8 |
| 39×12288×4096 | 0.4672 | 0.4665 | 0.4665 | 7 of 8 |

