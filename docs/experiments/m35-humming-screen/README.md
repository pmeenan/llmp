<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Experiment: M3.5 Humming Qualification Screen (`m35-humming-screen`)

## 1. Executive Summary

This experiment completes the M3.5 plan item **Humming screen** (`docs/plan.md` line 1407, D-053, D-085), conducting a coarse qualification screen of vLLM's Humming kernel library (commit `5b500b407a716e9dfcede04a5eba97a6eece0508`, Apache-2.0) on the NVIDIA Blackwell GB10 (`sm_121a`, 48 SMs) before considering any engine integration.

Under AGENTS.md Rule 3 and D-085, the pre-registered decision rule requires an operator speedup of **$\ge 10.0\%$** against llmpalooza's existing baseline kernels with cold-L2 working-set rotation to warrant model-level A/B evaluation and `src/kernels/` integration; if Humming loses, ties, or wins by $< 10.0\%$, the exact measured numbers are recorded and the screening stops without integrating Humming.

**Key Findings:**
1. **Numerical Accuracy:** All 4 screened operator variants passed numerical verification against an independent CPU FP32 reference with `max_abs_err: 0.0000e+00`, cosine similarity `1.00000`, 0 NaNs, and 0 Infs on unit-scale normalized operands.
2. **Performance Benchmarks:**
   - **Case 1 (NVFP4 W4A4 Grouped GEMM, Qwen3.8 prefill shapes):** Humming achieved slight speedups over CUTLASS 79d (`+6.2%` at batch 128, `+8.3%` at batch 512, and `+7.5%` at batch 2048), but failed to reach the pre-registered $\ge 10.0\%$ adoption threshold. Furthermore, this measured margin does not include the extra activation-quantization and sorting preparation overhead Humming requires.
   - **Case 2a (MXFP4 W4A8 Expert Product, DSpark decode/verify):** Humming suffered severe latency degradation (72x to 288x slower) compared to the native decode baseline for small row counts ($M \in [1, 16]$).
   - **Case 2b (MXFP4 W4A4 Expert Product, DSpark decode/verify):** Humming lost by 54% to 1080% relative to the baseline.
   - **Case 3 (W4A16 Grouped Decode, against `scale_atoms`):** Humming lost by 520% to 5600% across all decode row counts ($M \in [1, 16]$).
3. **D-085 Decision:** **REJECT**. Humming does not meet the $\ge 10.0\%$ speedup threshold on any screened operator on GB10 (`sm_121a`). Under D-085 and `docs/plan.md` line 1424, Humming is rejected and will not be integrated into `src/kernels/`. The source lock pin remains test/screen-only (`"use": "test"`).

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
| **MXFP4 W4A8 Products** | $M=8, N=1024, K=2048, E=64$, top-8 | 1052.7 | 14.5 | 72.599 | -7159.9% | Reject (deficit) |
| **MXFP4 W4A8 Products** | $M=32, N=1024, K=2048, E=64$, top-8 | 3255.3 | 18.9 | 172.696 | -17169.6% | Reject (deficit) |
| **MXFP4 W4A8 Products** | $M=64, N=1024, K=2048, E=64$, top-8 | 6063.0 | 21.0 | 288.369 | -28736.9% | Reject (deficit) |
| **MXFP4 W4A8 Products** | $M=128, N=1024, K=2048, E=64$, top-8 | 6049.5 | 23.2 | 260.753 | -25975.3% | Reject (deficit) |
| **MXFP4 W4A4 Products** | $M=8, N=1024, K=2048, E=64$, top-8 | 25.1 | 16.2 | 1.547 | -54.7% | Reject (deficit) |
| **MXFP4 W4A4 Products** | $M=32, N=1024, K=2048, E=64$, top-8 | 146.4 | 22.0 | 6.645 | -564.5% | Reject (deficit) |
| **MXFP4 W4A4 Products** | $M=64, N=1024, K=2048, E=64$, top-8 | 294.4 | 24.9 | 11.799 | -1079.9% | Reject (deficit) |
| **MXFP4 W4A4 Products** | $M=128, N=1024, K=2048, E=64$, top-8 | 296.9 | 27.9 | 10.657 | -965.7% | Reject (deficit) |
| **W4A16 Grouped Decode** | $M=10, N=1280, K=2560, E=512$, top-10 | 113.2 | 18.2 | 6.220 | -522.0% | Reject (deficit) |
| **W4A16 Grouped Decode** | $M=20, N=1280, K=2560, E=512$, top-10 | 214.6 | 20.4 | 10.525 | -952.5% | Reject (deficit) |
| **W4A16 Grouped Decode** | $M=40, N=1280, K=2560, E=512$, top-10 | 391.2 | 22.6 | 17.334 | -1633.4% | Reject (deficit) |
| **W4A16 Grouped Decode** | $M=80, N=1280, K=2560, E=512$, top-10 | 773.2 | 24.8 | 31.239 | -3023.9% | Reject (deficit) |
| **W4A16 Grouped Decode** | $M=160, N=1280, K=2560, E=512$, top-10 | 1545.7 | 26.9 | 57.383 | -5638.3% | Reject (deficit) |

---

## 5. Detailed Analysis

### Case 1: NVFP4 W4A4 Grouped GEMM (Qwen3.8 Prefill)
Humming uses a custom warp-specialized persistent grouped GEMM loop (`humming::GemmType::GROUPED_CONTIGUOUS`) with manual shared memory pipelines and asynchronous copy operations. On Blackwell GB10, Humming runs in 3985.5 $\mu\text{s}$ at batch 128 compared to CUTLASS 79d's 4250.5 $\mu\text{s}$ (+6.2% speedup), and 4000.9 $\mu\text{s}$ vs 4363.0 $\mu\text{s}$ (+8.3% speedup) at batch 512.
While Humming's isolated GEMM kernel is marginally faster, CUTLASS 79d integrates seamlessly with llmpalooza's native grouped layout and TMA infrastructure without requiring additional weight transposition or scale reformatting. Because the isolated margin (+6.2% to +8.3%) is below the pre-registered 10.0% threshold and would be further eroded by Humming's auxiliary input re-formatting overheads, Humming does not justify displacing CUTLASS 79d.

### Cases 2a & 2b: MXFP4 Expert Products (DSpark Decode/Verify)
For small row counts ($M \in [1, 16]$ tokens total routed across experts), Humming's tile-based warp-specialization and grid launch overhead impose massive latency penalties. At $M=8$ rows, Humming takes 1052.7 $\mu\text{s}$ for W4A8, whereas the native decode baseline executes in 14.5 $\mu\text{s}$. Humming was designed for high-concurrency batch prefill workloads, making its architectural design fundamentally unsuitable for low-latency speculative decoding or verify loops.

### Case 3: W4A16 Grouped Decode
Similar to Case 2, Humming's grouped GEMM structure incurs severe tile waste when processing single-token or small-batch decode requests ($M=10$ to $M=160$). Llmpalooza's `llmp.decode.grouped.nvfp4.scale_atoms` kernel is specialized for decode geometries with direct atom-coalesced loads, beating Humming by 6x to 57x.

---

## 6. Conclusion & Gate Decision

In accordance with D-085 and `docs/plan.md` line 1424:
- Humming failed to achieve the $\ge 10.0\%$ speedup threshold on any screened operator.
- Humming is **rejected** for inclusion in `src/kernels/`.
- Humming remains pinned in `third_party/sources.lock.json` solely as a test/benchmark component (`"use": "test"`), ensuring build reproducibility without entering production serving paths.
- Milestone item `Humming screen` in `docs/plan.md` line 1407 is closed as complete with rejection documented.
