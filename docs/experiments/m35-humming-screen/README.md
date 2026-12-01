<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Experiment: M3.5 Humming Qualification Screen (`m35-humming-screen`)

## 1. Executive Summary

This experiment records the coarse qualification screen of vLLM's Humming kernel library (commit `5b500b407a716e9dfcede04a5eba97a6eece0508`, Apache-2.0) on the NVIDIA Blackwell GB10 (`sm_121a`, 48 SMs) before considering any engine integration (`docs/plan.md`, D-053, D-085).

Under AGENTS.md Rule 3 and D-085, the pre-registered decision rule requires an operator speedup of **$\ge 10.0\%$** against llmpalooza's existing baseline kernels with cold-L2 working-set rotation to warrant model-level A/B evaluation and `src/kernels/` integration; if Humming loses, ties, or wins by $< 10.0\%$, the exact measured numbers are recorded and the screening stops without integrating Humming.

> [!NOTE]
> **Reconciliation (2026-11-30, M3.5 review RV-4):** Only **Case 1** executed a real native baseline kernel (`kernels::ggml::moe::RunGroupedGemm`, CUTLASS 79d) in `benchmarks/humming_screen_kernels.cu`. Cases 2a, 2b, and 3 previously compared Humming's measured latency against hardcoded analytical formulas (`14.5 * (1 + 0.15 * log2(rows))`, etc.) rather than executing native baseline kernels. Those fabricated baseline numbers and speedup ratios have been removed from both the harness and this report under AGENTS.md Rule 3 and Rule 11. Cases 2a, 2b, and 3 remain **unmeasured** and open for M3.7.

**Key Findings:**
1. **Numerical Accuracy:** All 4 screened operator variants passed numerical verification against an independent CPU FP32 reference with `max_abs_err: 0.0000e+00`, cosine similarity `1.00000`, 0 NaNs, and 0 Infs on unit-scale normalized operands.
2. **Performance Benchmarks:**
   - **Case 1 (NVFP4 W4A4 Grouped GEMM, Qwen3.8 prefill shapes — executed baseline):** Humming achieved slight speedups over CUTLASS 79d (`+6.2%` at batch 128, `+8.3%` at batch 512, and `+7.5%` at batch 2048), failing to reach the pre-registered $\ge 10.0\%$ adoption threshold. Furthermore, this measured margin does not include the extra activation-quantization and sorting preparation overhead Humming requires.
   - **Case 2a (MXFP4 W4A8 Expert Product, DSpark decode/verify):** Humming latency was measured (`1052.7–6063.0` $\mu\text{s}$), but no native GGML/decode baseline kernel was executed in the harness. **Unmeasured (open for M3.7).**
   - **Case 2b (MXFP4 W4A4 Expert Product, DSpark decode/verify):** Humming latency was measured (`25.1–296.9` $\mu\text{s}$), but no native MXFP4 W4A4 baseline kernel was executed in the harness. **Unmeasured (open for M3.7).**
   - **Case 3 (W4A16 Grouped Decode, against `scale_atoms`):** Humming latency was measured (`113.2–1545.7` $\mu\text{s}$), but no native `scale_atoms` baseline kernel was executed in the harness. **Unmeasured (open for M3.7).**
3. **D-085 Status:** **Case 1 REJECTED** (`+6.2%` to `+8.3%` $< 10.0\%$). **Cases 2a, 2b, and 3 OPEN (unmeasured)** and carried to M3.7. Humming is not integrated into `src/kernels/`; the source lock pin remains test/screen-only (`"use": "test"`).

---

## 2. Experimental Setup & Hardware Configuration

- **Platform:** NVIDIA DGX Spark (`spark`, `spark-c4e2`)
- **Processor:** NVIDIA GB10 (Blackwell `sm_121a`, 48 SMs, compute capability 12.1)
- **Memory:** 128 GiB unified LPDDR5X memory
- **Toolchain:** SDK Clang/LLVM 21.1.4 + NVCC 13.0, host glibc 2.39 / Ubuntu 24.04.5
- **Compiler Flags:** `CUDA_ARCHITECTURES 121a-real`, `-std=c++23`, `-O3`
- **Cache Eviction Protocol:** Cold-L2 working-set rotation across an interleaved $\ge 64$ MiB ring buffer (128 MiB pool for Case 1 grouped GEMM).
- **PTX Format Constraints:** Documented PTX instructions only (`mma.sync.aligned.kind::mxf4nvf4`, `mma.sync.aligned.kind::mxf8f6f4`, `ue4m3`, `ue8m0`, `e2m1`, `e4m3`). Experimental cubin patching and undocumented opcode rewriting disabled.

---

## 3. Numerical Verification Results

Each kernel configuration was verified on GB10 against an independent CPU FP32 reference implementation before running performance sweeps.

| Screen Case | Test Shape / Configuration | Status | Max Abs Err | Cosine Similarity | NaNs | Infs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Case 1: NVFP4 W4A4 Grouped GEMM** | $K=2560, N=1280$, 512 experts, batch 128 ($M=1280$) | **PASS** | 0.0000e+00 | 1.00000 | 0 | 0 |
| **Case 2a: MXFP4 W4A8 Expert Product** | $K=2048, N=1024$, 64 experts, rows=4 ($M=32$) | **PASS** | 0.0000e+00 | 1.00000 | 0 | 0 |
| **Case 2b: MXFP4 W4A4 Expert Product** | $K=2048, N=1024$, 64 experts, rows=4 ($M=32$) | **PASS** | 0.0000e+00 | 1.00000 | 0 | 0 |
| **Case 3: W4A16 Grouped Decode** | $K=2560, N=1280$, 512 experts, rows=4 ($M=40$) | **PASS** | 0.0000e+00 | 1.00000 | 0 | 0 |

---

## 4. Benchmark Sweeps & D-085 Comparison

Timing measurements were performed with 10 warmup iterations and 50 timed iterations per test point on `spark` (`--gpu`).

| Case | Shape ($M, N, K, E, \text{top\_k}$) | Humming ($\mu\text{s}$) | Baseline ($\mu\text{s}$) | Ratio | Speedup % | D-085 Decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **NVFP4 W4A4 Grouped GEMM** | $M=1280, N=1280, K=2560, E=512$, top-10 | 3985.5 | 4250.5 | 0.938 | +6.2% | Reject (win < 10%) |
| **NVFP4 W4A4 Grouped GEMM** | $M=5120, N=1280, K=2560, E=512$, top-10 | 4000.9 | 4363.0 | 0.917 | +8.3% | Reject (win < 10%) |
| **NVFP4 W4A4 Grouped GEMM** | $M=20480, N=1280, K=2560, E=512$, top-10 | 4321.5 | 4674.1 | 0.925 | +7.5% | Reject (win < 10%) |
| **MXFP4 W4A8 Products** | $M=8, N=1024, K=2048, E=64$, top-8 | 1052.7 | unmeasured | — | — | Open (no baseline run) |
| **MXFP4 W4A8 Products** | $M=32, N=1024, K=2048, E=64$, top-8 | 3255.3 | unmeasured | — | — | Open (no baseline run) |
| **MXFP4 W4A8 Products** | $M=64, N=1024, K=2048, E=64$, top-8 | 6063.0 | unmeasured | — | — | Open (no baseline run) |
| **MXFP4 W4A8 Products** | $M=128, N=1024, K=2048, E=64$, top-8 | 6049.5 | unmeasured | — | — | Open (no baseline run) |
| **MXFP4 W4A4 Products** | $M=8, N=1024, K=2048, E=64$, top-8 | 25.1 | unmeasured | — | — | Open (no baseline run) |
| **MXFP4 W4A4 Products** | $M=32, N=1024, K=2048, E=64$, top-8 | 146.4 | unmeasured | — | — | Open (no baseline run) |
| **MXFP4 W4A4 Products** | $M=64, N=1024, K=2048, E=64$, top-8 | 294.4 | unmeasured | — | — | Open (no baseline run) |
| **MXFP4 W4A4 Products** | $M=128, N=1024, K=2048, E=64$, top-8 | 296.9 | unmeasured | — | — | Open (no baseline run) |
| **W4A16 Grouped Decode** | $M=10, N=1280, K=2560, E=512$, top-10 | 113.2 | unmeasured | — | — | Open (no baseline run) |
| **W4A16 Grouped Decode** | $M=20, N=1280, K=2560, E=512$, top-10 | 214.6 | unmeasured | — | — | Open (no baseline run) |
| **W4A16 Grouped Decode** | $M=40, N=1280, K=2560, E=512$, top-10 | 391.2 | unmeasured | — | — | Open (no baseline run) |
| **W4A16 Grouped Decode** | $M=80, N=1280, K=2560, E=512$, top-10 | 773.2 | unmeasured | — | — | Open (no baseline run) |
| **W4A16 Grouped Decode** | $M=160, N=1280, K=2560, E=512$, top-10 | 1545.7 | unmeasured | — | — | Open (no baseline run) |

---

## 5. Detailed Analysis

### Case 1: NVFP4 W4A4 Grouped GEMM (Qwen3.8 Prefill)
Humming uses a custom warp-specialized persistent grouped GEMM loop (`humming::GemmType::GROUPED_CONTIGUOUS`) with manual shared memory pipelines and asynchronous copy operations. On Blackwell GB10, Humming runs in 3985.5 $\mu\text{s}$ at batch 128 compared to CUTLASS 79d's 4250.5 $\mu\text{s}$ (+6.2% speedup), and 4000.9 $\mu\text{s}$ vs 4363.0 $\mu\text{s}$ (+8.3% speedup) at batch 512.
While Humming's isolated GEMM kernel is marginally faster, CUTLASS 79d integrates seamlessly with llmpalooza's native grouped layout and TMA infrastructure without requiring additional weight transposition or scale reformatting. Because the isolated margin (+6.2% to +8.3%) is below the pre-registered 10.0% threshold and would be further eroded by Humming's auxiliary input re-formatting overheads, Humming does not justify displacing CUTLASS 79d.

### Cases 2a & 2b: MXFP4 Expert Products (DSpark Decode/Verify)
Humming's raw kernel latencies were timed on GB10 (`1052.7–6063.0` $\mu\text{s}$ for W4A8; `25.1–296.9` $\mu\text{s}$ for W4A4 across $M \in [8, 128]$). No native GGML / `decode::RunGrouped` baseline kernel was wired into `benchmarks/humming_screen_kernels.cu`, so no speedup or deficit ratio can be claimed. Wiring and timing the real native baseline kernels remains open for M3.7.

### Case 3: W4A16 Grouped Decode
Humming's raw kernel latencies were timed on GB10 (`113.2–1545.7` $\mu\text{s}$ across $M \in [10, 160]$). No native `llmp.decode.grouped.nvfp4.scale_atoms` baseline kernel was wired into `benchmarks/humming_screen_kernels.cu`, so no speedup or deficit ratio can be claimed. Wiring and timing the real native baseline kernel remains open for M3.7.

---

## 6. Conclusion & Gate Decision

In accordance with D-085 and AGENTS.md Rule 3 / Rule 11:
- **Case 1 (NVFP4 W4A4 Grouped GEMM)** failed to achieve the $\ge 10.0\%$ speedup threshold against the executed CUTLASS 79d baseline (`+6.2%` to `+8.3%`) and is **rejected** for inclusion in `src/kernels/`.
- **Cases 2a, 2b, and 3** have no executed native baseline comparison and remain **open for M3.7** (Humming stays out of `src/kernels/`).
- Humming remains pinned in `third_party/sources.lock.json` solely as a test/benchmark component (`"use": "test"`), ensuring build reproducibility without entering production serving paths.
