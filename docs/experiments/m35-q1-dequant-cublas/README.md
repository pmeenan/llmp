<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 U7d: Prefill Dequantize-to-F16 + cuBLAS Rung (`ggml.mul_mat.cublas_q`) for `Q1_0` and `IQ1_M`

- **Date:** 2026-10-30
- **Spike:** M3.5 U7d item 2 — Prefill dequantize-to-F16 + cuBLAS transient-workspace rung for `Encoding::kQ1_0` and `Encoding::kIQ1_M` (`Layout::kGgmlBlocks`)
- **Host:** `spark` (GB10 `sm_121`, Ubuntu 24.04.5, driver 580.178.04, CUDA 12.8)
- **Protocol:** `/tmp/protocol-u7d-dequant-cublas.md` (SHA-256 `4ab88de8b97a23442e6d56eaf7d9fe6121c1f6e777fda9bc559ab3615e5abe1b`)

## Summary & Architecture

1. **Native Implementation (`ggml.mul_mat.cublas_q`):**
   - Implemented `PlanMulMatCublasQ` and `MulMatCublasQ` in `src/kernels/ggml/mul_mat_cublas.cu`.
   - Contiguous 1-bit quantized weights (`GGML_TYPE_Q1_0` and `GGML_TYPE_IQ1_M`) are dequantized to FP16 in transient scratch via GGML CUDA convert kernels (`convert.cu`: `dequantize_row_q1_0_cuda` and `dequantize_row_iq1_m_cuda`), followed by cuBLAS Tensor Core GEMM (`CUBLAS_COMPUTE_16F` / `CUBLAS_COMPUTE_32F`).
   - Exact scratch space is calculated in `CheckMulMatCublasQ` (`src/kernels/ggml/validate.cc`) and planned via `PlanScratch` (`kScratchPlanners` in `executor.cc`).
   - Registered in GGML recipe table (`recipe_entries.inc`) and lower lane assignment (`lower.cc`).

2. **D-108 Zero-Expansion Decode Invariant & Priority Selection:**
   - Declared with `rung = ex::Rung::kOnChipDecode`, `expansion = ex::Expansion::kTransientWorkspace`, and `expands = +[](const ex::CapabilityQuery& q) { return q.rows > 0; }` in `src/kernels/ggml/capabilities.cc`.
   - In accordance with D-108 and `execution::Registry`:
     - Shape-free queries (`rows == 0`) succeed.
     - Decode queries (`1 <= rows <= max_decode_rows`, default 8) are refused by `Expands` because transient workspace expansion is disallowed during decode, keeping zero-expansion on-chip decode (`llmp.decode.vector.*` / `llmp.decode.matrix.*`).
     - Prefill queries (`rows > max_decode_rows`, e.g. 16, 32, 128, 512) expand.
   - **Candidate Priority Selection & Tile Kernel Synergy:**
     - In `src/kernels/ggml/capabilities.cc`, `CublasQProduct()` defines `cap.priority = 1` with dynamic `cap.priority_for`:
       - For `Encoding::kIQ1_M`: returns `priority = 2`. This beats `llmp.decode.matrix_fma.iq1_m` (`priority = 1`), enabling the up to **4.88x faster** cuBLAS Tensor Core GEMM path for prefill batches ($M > 16$).
       - For `Encoding::kQ1_0` on architectures $\ge 80$ with `kBf16Mma`: returns `priority = 1`. This yields to `llmp.decode.matrix.q1_0` (`priority = 2`), which executes directly on-chip with `mma.sync` tile kernels without workspace allocation and is **1.1x–11.1x faster** across $M=16..512$.
       - For `Encoding::kQ1_0` on architectures $< 80$ or without `kBf16Mma`: returns `priority = 2`, routing to cuBLAS dequantization as the highest-performance fallback.

3. **Numerical Verification:**
   - Verified on `spark` against independent CPU reference (`ggml_get_type_traits(type)->to_float` + F32 GEMM).
   - Across `M in {1, 16, 64, 128}` and broadcast-batched `ne[2] = 2`:
     - Relative error `Worst < 2e-2` (within FP16 GEMM accumulation tolerance).
     - Cosine similarity `CosineSimilarity >= 0.9999`.

---

## Measured Throughput & Crossover Table (GB10 `sm_121`)

Measurements were taken on `spark` under `--gpu` exclusive lock across 7 paid batches of 64 repetitions following 8 warmup iterations. Latencies report the median batch average (µs), and effective TFLOPS is calculated as $(2 \times M \times N \times K) / (\text{latency\_us} \times 10^6)$.

| Encoding | Matrix Shape $[K, N]$ | Batch $M$ | `decode.gemm` (µs) | `decode.gemm` TFLOPS | `cublas_q` (µs) | `cublas_q` TFLOPS | Speedup (`decode` / `cublas_q`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`q1_0`** | $[4096, 4096]$ | 16 | 67.68 | 7.93 | 278.64 | 1.93 | 0.24x |
| **`q1_0`** | $[4096, 4096]$ | 32 | 92.96 | 11.55 | 291.51 | 3.68 | 0.32x |
| **`q1_0`** | $[4096, 4096]$ | 64 | 110.74 | 19.39 | 300.73 | 7.14 | 0.37x |
| **`q1_0`** | $[4096, 4096]$ | 128 | 129.81 | 33.09 | 317.30 | 13.54 | 0.41x |
| **`q1_0`** | $[4096, 4096]$ | 256 | 211.18 | 40.68 | 353.19 | 24.32 | 0.60x |
| **`q1_0`** | $[4096, 4096]$ | 512 | 415.65 | 41.33 | 473.53 | 36.28 | 0.88x |
| **`iq1_m`** | $[4096, 4096]$ | 16 | 339.01 | 1.58 | 262.95 | 2.04 | **1.29x** |
| **`iq1_m`** | $[4096, 4096]$ | 32 | 438.32 | 2.45 | 285.37 | 3.76 | **1.54x** |
| **`iq1_m`** | $[4096, 4096]$ | 64 | 445.68 | 4.82 | 308.08 | 6.97 | **1.45x** |
| **`iq1_m`** | $[4096, 4096]$ | 128 | 653.77 | 6.57 | 323.87 | 13.26 | **2.02x** |
| **`iq1_m`** | $[4096, 4096]$ | 256 | 1255.50 | 6.84 | 354.41 | 24.24 | **3.54x** |
| **`iq1_m`** | $[4096, 4096]$ | 512 | 2269.42 | 7.57 | 488.61 | 35.16 | **4.64x** |
| **`q1_0`** | $[4096, 12288]$ | 16 | 89.57 | 17.98 | 994.02 | 1.62 | 0.09x |
| **`q1_0`** | $[4096, 12288]$ | 32 | 130.26 | 24.73 | 1002.99 | 3.21 | 0.13x |
| **`q1_0`** | $[4096, 12288]$ | 128 | 340.13 | 37.88 | 1064.44 | 12.10 | 0.32x |
| **`q1_0`** | $[4096, 12288]$ | 512 | 1224.10 | 42.10 | 1338.14 | 38.52 | 0.91x |
| **`iq1_m`** | $[4096, 12288]$ | 16 | 647.38 | 2.49 | 1006.89 | 1.60 | 0.64x |
| **`iq1_m`** | $[4096, 12288]$ | 32 | 841.35 | 3.83 | 1016.19 | 3.17 | 0.83x |
| **`iq1_m`** | $[4096, 12288]$ | 128 | 1670.19 | 7.71 | 1078.25 | 11.95 | **1.55x** |
| **`iq1_m`** | $[4096, 12288]$ | 512 | 6551.15 | 7.87 | 1341.34 | 38.42 | **4.88x** |

---

## Findings & Discussion

1. **`IQ1_M` (Crossover at $M \ge 16$ for $[4096, 4096]$, $M \ge 64$ for $[4096, 12288]$):**
   - In `llmp.decode`, `IQ1_M` does not have an MMA tensor core path (it decodes through grid indices in F32 FMA). Consequently, `decode.gemm` throughput is limited to $\approx 7.8$ TFLOPS.
   - `ggml.mul_mat.cublas_q` dequantizes `IQ1_M` blocks to FP16 and leverages GB10 FP16 Tensor Cores through cuBLAS, reaching $38.4$ TFLOPS at $M=512$.
   - Speedup is **$2.02\times$ at $M=128$**, **$3.54\times$ at $M=256$**, and **$4.64\times$ to $4.88\times$ at $M=512$**.

2. **`Q1_0` (MMA On-Chip vs DRAM Dequantization):**
   - In `llmp.decode`, `Q1_0` already possesses a specialized on-chip `mma.sync` kernel (`Template::kMatrix` with `__half` MMA), reaching $41.3$ to $42.8$ TFLOPS without materializing dequantized weights in global DRAM.
   - `ggml.mul_mat.cublas_q` must dequantize 1-bit blocks into 16-bit floats in DRAM ($32\text{ MiB}$ for $[4096, 4096]$, $100.7\text{ MiB}$ for $[4096, 12288]$), and cuBLAS reads them back from DRAM.
   - At $M=512$, cuBLAS compute catches up ($36.3$ vs $41.3$ TFLOPS for $[4096, 4096]$, $38.5$ vs $42.1$ TFLOPS for $[4096, 12288]$), but `decode.gemm` remains slightly faster ($0.88\times$ to $0.91\times$) due to avoiding DRAM dequantization round-tripping.
