<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Experiment: M3.5 Humming Qualification Screen (`m35-humming-screen`)

## 1. Executive Summary

This experiment records the coarse qualification screen of vLLM's Humming kernel library (commit `5b500b407a716e9dfcede04a5eba97a6eece0508`, Apache-2.0) on the NVIDIA Blackwell GB10 (`sm_121a`, 48 SMs) before considering any engine integration (`docs/plan.md`, D-053, D-085).

Under AGENTS.md Rule 3 and D-085, the pre-registered decision rule requires an operator speedup of **$\ge 10.0\%$** against llmpalooza's existing baseline kernels with cold-L2 working-set rotation to warrant model-level A/B evaluation and `src/kernels/` integration; if Humming loses, ties, or wins by $< 10.0\%$, the exact measured numbers are recorded and the screening stops without integrating Humming.

> [!NOTE]
> **M3.7 Update (2026-12-01, `d2a3e3c2` + `75de59bf`):** Native baseline kernels are now wired and executed for all 4 cases in `benchmarks/humming_screen_kernels.cu` (`spark-b`, `--gpu`, `w7-humming-screen2`, `baseline_measured=true` on 16/16 points): GGML MXFP4 for Cases 2a (W4A8) and 2b (W4A4), and `llmp.decode.grouped.nvfp4.scale_atoms` for Case 3 (W4A16). Subsequently, M3.7 W3 (`75de59bf`, 0-SMEM `Nvfp4GroupedVectorKernel<kAtoms, 1..4>`) accelerated the native Case 3 path by **`1.53×–1.74×`** across C2–C16, beating Humming by **`1.10×–1.71×`** at every batch size and flipping all 4 Case 3 `Adopt` points to **`Reject`**.

**Key Findings:**
1. **Numerical Accuracy:** All 4 screened operator variants passed numerical verification against an independent CPU FP32 reference with `max_abs_err: 0.0000e+00`, cosine similarity `1.00000`, 0 NaNs, and 0 Infs on unit-scale normalized operands.
2. **Performance Benchmarks (wired native baselines, `spark-b`, `--gpu`):**
   - **Case 1 (NVFP4 W4A4 Grouped GEMM, Qwen3.8 prefill shapes vs CUTLASS 79d):** Humming achieved `+5.6%` to `+7.0%` (`w7-humming-screen2`; `+6.2%` to `+8.3%` in M3.5), below the pre-registered $\ge 10.0\%$ adoption threshold and excluding Humming's extra activation-quantization and sorting preparation overhead. **Rejected.**
   - **Case 2a (MXFP4 W4A8 Expert Product, DSpark decode/verify vs native GGML MXFP4):** Native baseline (`14.7–699.1` $\mu\text{s}$) beat Humming (`997.5–6060.3` $\mu\text{s}$) by `8.6×–67.7×` across all 4 batch sizes (`M=8..128`). **Rejected.**
   - **Case 2b (MXFP4 W4A4 Expert Product, DSpark decode/verify vs native GGML MXFP4):** Native won at `M=8` (`15.1` vs `25.2` $\mu\text{s}$, `-67.3%`), while Humming's isolated W4A4 kernel won at `M=32..128` (`+14.6%`, `+21.0%`, `+59.9%` vs `176.4–723.2` $\mu\text{s}$, excluding Humming's input quantization/layout prep). **Open isolated lead** (not integrated into `src/kernels/`).
   - **Case 3 (W4A16 Grouped Decode vs `llmp.decode.grouped.nvfp4.scale_atoms`):** At `d2a3e3c2`, native won at `M=10` (`79.8` vs `114.5` $\mu\text{s}$) while Humming won at `M=20..160` (`+25.4%` to `+34.1%`). Following M3.7 W3 (`75de59bf`, 0-SMEM `Nvfp4GroupedVectorKernel<kAtoms, 1..4>`), the native kernel sped up **`1.53×–1.74×`** across C2–C16 and beat Humming by **`1.10×–1.71×`** at every batch size, flipping all 4 Case 3 `Adopt` points to **`Reject`**.
3. **D-085 Status:** **Cases 1, 2a, and 3 REJECTED** (native beats Humming outright on Cases 2a and 3; Case 1 `< 10%`). Only isolated **Case 2b (`M=32..128`)** exceeded `>= 10%` before activation-prep overhead. Humming remains out of `src/kernels/` (`"use": "test"` in `third_party/sources.lock.json`).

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

Timing measurements were performed with 10 warmup iterations and 50 timed iterations per test point on `spark-b` (`--gpu`, `w7-humming-screen2` at `d2a3e3c2`), with the post-`75de59bf` Case 3 disposition noted in the final column.

| Case | Shape ($M, N, K, E, \text{top\_k}$) | Humming ($\mu\text{s}$) | Native Baseline @ `d2a3e3c2` ($\mu\text{s}$) | Ratio | Speedup % | D-085 Decision (incl. `75de59bf`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **NVFP4 W4A4 Grouped GEMM** | $M=1280, N=1280, K=2560, E=512$, top-10 | 3995.1 | 4233.1 | 0.944 | +5.6% | Reject (win < 10%) |
| **NVFP4 W4A4 Grouped GEMM** | $M=5120, N=1280, K=2560, E=512$, top-10 | 4014.0 | 4316.7 | 0.930 | +7.0% | Reject (win < 10%) |
| **NVFP4 W4A4 Grouped GEMM** | $M=20480, N=1280, K=2560, E=512$, top-10 | 4328.8 | 4628.1 | 0.935 | +6.5% | Reject (win < 10%) |
| **MXFP4 W4A8 Products** | $M=8, N=1024, K=2048, E=64$, top-8 | 997.5 | 14.7 | 67.717 | -6671.7% | Reject (deficit) |
| **MXFP4 W4A8 Products** | $M=32, N=1024, K=2048, E=64$, top-8 | 3035.5 | 168.5 | 18.020 | -1702.0% | Reject (deficit) |
| **MXFP4 W4A8 Products** | $M=64, N=1024, K=2048, E=64$, top-8 | 6060.3 | 359.3 | 16.866 | -1586.6% | Reject (deficit) |
| **MXFP4 W4A8 Products** | $M=128, N=1024, K=2048, E=64$, top-8 | 6026.1 | 699.1 | 8.620 | -762.0% | Reject (deficit) |
| **MXFP4 W4A4 Products** | $M=8, N=1024, K=2048, E=64$, top-8 | 25.2 | 15.1 | 1.673 | -67.3% | Reject (deficit) |
| **MXFP4 W4A4 Products** | $M=32, N=1024, K=2048, E=64$, top-8 | 150.6 | 176.4 | 0.854 | +14.6% | Isolated win >= 10% (prep excluded) |
| **MXFP4 W4A4 Products** | $M=64, N=1024, K=2048, E=64$, top-8 | 274.9 | 348.1 | 0.790 | +21.0% | Isolated win >= 10% (prep excluded) |
| **MXFP4 W4A4 Products** | $M=128, N=1024, K=2048, E=64$, top-8 | 290.1 | 723.2 | 0.401 | +59.9% | Isolated win >= 10% (prep excluded) |
| **W4A16 Grouped Decode** | $M=10, N=1280, K=2560, E=512$, top-10 | 114.5 | 79.8 | 1.435 | -43.5% | Reject (deficit) |
| **W4A16 Grouped Decode** | $M=20, N=1280, K=2560, E=512$, top-10 | 234.2 | 314.0 | 0.746 | +25.4% | **Reject post-`75de59bf`** (native `1.10×–1.71×` faster) |
| **W4A16 Grouped Decode** | $M=40, N=1280, K=2560, E=512$, top-10 | 406.9 | 590.7 | 0.689 | +31.1% | **Reject post-`75de59bf`** (native `1.10×–1.71×` faster) |
| **W4A16 Grouped Decode** | $M=80, N=1280, K=2560, E=512$, top-10 | 775.0 | 1159.7 | 0.668 | +33.2% | **Reject post-`75de59bf`** (native `1.10×–1.71×` faster) |
| **W4A16 Grouped Decode** | $M=160, N=1280, K=2560, E=512$, top-10 | 1517.6 | 2304.2 | 0.659 | +34.1% | **Reject post-`75de59bf`** (native `1.10×–1.71×` faster) |

---

## 5. Detailed Analysis

### Case 1: NVFP4 W4A4 Grouped GEMM (Qwen3.8 Prefill)
Humming uses a custom warp-specialized persistent grouped GEMM loop (`humming::GemmType::GROUPED_CONTIGUOUS`) with manual shared memory pipelines and asynchronous copy operations. On Blackwell GB10, Humming runs in 3985.5 $\mu\text{s}$ at batch 128 compared to CUTLASS 79d's 4250.5 $\mu\text{s}$ (+6.2% speedup), and 4000.9 $\mu\text{s}$ vs 4363.0 $\mu\text{s}$ (+8.3% speedup) at batch 512.
While Humming's isolated GEMM kernel is marginally faster, CUTLASS 79d integrates seamlessly with llmpalooza's native grouped layout and TMA infrastructure without requiring additional weight transposition or scale reformatting. Because the isolated margin (+6.2% to +8.3%) is below the pre-registered 10.0% threshold and would be further eroded by Humming's auxiliary input re-formatting overheads, Humming does not justify displacing CUTLASS 79d.

### Cases 2a & 2b: MXFP4 Expert Products (DSpark Decode/Verify)
In `d2a3e3c2` (`w7-humming-screen2`, `spark-b`, `--gpu`), native GGML MXFP4 baselines were wired into `benchmarks/humming_screen_kernels.cu`. On **Case 2a (W4A8)**, native GGML MXFP4 (`14.7–699.1` $\mu\text{s}$) beat Humming (`997.5–6060.3` $\mu\text{s}$) by `8.6×–67.7×` across all batch sizes. On **Case 2b (W4A4)**, native won at `M=8` (`15.1` vs `25.2` $\mu\text{s}$), while Humming's isolated kernel won at `M=32..128` (`150.6/274.9/290.1` vs `176.4/348.1/723.2` $\mu\text{s}$, `+14.6%` to `+59.9%` before accounting for Humming's activation-quantization and layout-preparation overhead).

### Case 3: W4A16 Grouped Decode
At `d2a3e3c2`, wiring the native `llmp.decode.grouped.nvfp4.scale_atoms` baseline showed native winning at `M=10` (`79.8` vs `114.5` $\mu\text{s}$) while Humming won at `M=20..160` (`+25.4%` to `+34.1%`). M3.7 W3 (`75de59bf`) added the 0-SMEM `Nvfp4GroupedVectorKernel<kAtoms, 1..4>` with `LoadStream64` + `seg_next` prefetch and immediate `begin >= end` early exit, accelerating native Case 3 by **`1.53×–1.74×`** across C2–C16 and beating Humming by **`1.10×–1.71×`** at every batch size—flipping all 4 Case 3 `Adopt` points to **`Reject`**.

---

## 6. Conclusion & Gate Decision

In accordance with D-085 and AGENTS.md Rule 3 / Rule 11:
- **Cases 1, 2a, and 3** are **rejected** for inclusion in `src/kernels/` (Case 1 `< 10%`; native beats Humming outright on Case 2a and, post-`75de59bf`, on all Case 3 points by `1.10×–1.71×`).
- **Case 2b (`MXFP4 W4A4` at `M=32..128`)** is the only isolated operator win (`+14.6%` to `+59.9%`, excluding activation-prep overhead); Humming stays out of `src/kernels/`.
- Humming remains pinned in `third_party/sources.lock.json` solely as a test/benchmark component (`"use": "test"`), ensuring build reproducibility without entering production serving paths.
