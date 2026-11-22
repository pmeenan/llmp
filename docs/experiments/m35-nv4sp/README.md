<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# NV4-SPEED: NVFP4 8K prefill and C4 decode speedups (M3.5, 2026-11-22)

Slice NV4-SPEED profiles and optimizes declared-W4A4 NVFP4 8K prefill and C4
decode on `spark-b` (GB10, `sm_121a`), targeting `qwen3.8-27b-nvfp4` (artifact
`16271518...`, already quality-approved in NV4-REGATE) and verifying cross-model
wins on `llama33-70b-nvfp4` (artifact `75ad562e...`).

## 1. Baseline Census (`nv4sp-census1`, `spark-b`, `--gpu`, `main` `0a8cee3f`)

### 8K Prefill (`3,822.2 ms` wall, `3,758.1 ms` busy; 2 chunks of 4,096 rows)

| Kernel / Class | ms | Calls | Avg us | Root cause / Finding |
| --- | --- | --- | --- | --- |
| `down_proj` NVFP4 GEMM (`32x40`, K=17,408, N=5,120) | **778.3** | 126 | 6,177.2 | `fp4_gemm.cu` had `m > 4096` (strict `>`), disabling CTA swizzle at the 4,096-row prefill chunk and thrashing L2 (118 TFLOP/s vs 265 TFLOP/s on `gate`/`up`) |
| `gate`+`up` NVFP4 GEMM (`32x136`, K=5,120, N=17,408) | 694.5 | 252 | 2,755.8 | Same `m > 4096` swizzle bug (huge 1.81x impact on Llama 70B `gate`/`up` too) |
| `QuantizeRowsOnePass<Gated>` (`down_proj` GLU+quant) | 443.9 | 126 | 3,522.9 | Reads 570 MB F32 (`gate`+`up`) + writes 40 MB FP4 (282 ms DRAM floor) + 5-point `ScaleError` search |
| ModelOpt per-tensor FP8 GEMMs (`qkv`, `o`, `z`, `q`, `kv`) | 833.0 | 413 | — | Non-blockwise `PerRowGemm` screened in `nv4sp-scr2`: only 1.01–1.03x over blockwise (not worth diverging) |
| `GdnChunkedKernel` + `Bf16Kernel` + `wmma` | 329.8 | 384 | — | GDN prefill |
| `llmp_fa2::Forward` + full-attn (`mul`/`rope`/`norm`/`sigmoid`) | 280.2 | 155 | — | Full attention |
| `rms_norm_f32` | 184.7 | 254 | 727.2 | F32 norm |
| `fp8::QuantizeKernel` + `fp4::QuantizeRowsKernel` | 190.9 | 381 | — | Already shared via `shared_fp8_inputs` / `shared_fp4_inputs` |

### C4 Decode (`100.40 ms/step` wall, `99.26 ms/step` busy; 4 rows/step)

| Kernel | ms/step | Calls/step | Avg us | Root cause / Finding |
| --- | --- | --- | --- | --- |
| `gate`+`up` `llmp.nvfp4.gemm.cutlass` (`1x136`) | 29.56 | 128 | 231.0 | `kFp4Gemm` marked `Expansion::kTransientWorkspace`, so `registry.cc` rejected it at `rows <= max_decode_rows`, falling back to `llmp.nvfp4.gemm.cutlass` (no `shared_fp4_inputs`, no `fp4_glu_gemm`) |
| `down_proj` `llmp.nvfp4.gemm.cutlass` (`1x40`) | 15.60 | 64 | 243.7 | Same fallback; `kFp4GluMinRows = 128` also blocked `fp4_glu_gemm` (residual) at 4 rows despite `nv4bias` measuring 1.14–1.23x (27B) and 1.09–1.15x (70B) at 4–32 rows |
| `QuantizeDenseRows` (GGML) | 3.76 | 193 | 19.5 | Unshared per-product quantization on all 193 NVFP4 products |
| `lm_head` `llmp.nvfp4.gemm.cutlass` (`1x1940`) | 3.16 | 1 | 3,155.5 | `StagedAtomsKernel` (`vector.nvfp4.scale_atoms`) is faster at 4 rows for `K <= 8,192` |
| `VectorOutsKernel<Fp8ScaledSplit, 4, 2, 1>` | 37.71 | 176 | — | Attention / GDN ModelOpt FP8 linears |

## 2. Operator Screens (`nv4sp-scr1`, `nv4sp-swz`, `nv4sp-scr2`, `spark-b`, `--gpu`)

### CUTLASS NVFP4 Swizzle & Tile Screen (`rows = 4,096`, `relative_rms = 0` on all cells)

`PP128x128x256` with `swizzle = 8, AlongN` beat `Coop128x128x256`, `Coop128x256x128`,
and `Coop256x128x128` on every shape. Across `{512, 1024, 2048, 4096, 8192}`,
swizzling wins cleanly from `m >= 4096` and loses or ties below `4096`:

| Shape (`M = 4,096`) | `swz1` (incumbent, `m > 4096` false) | `swz8N` (`m >= 4096`) | Speedup |
| --- | --- | --- | --- |
| `qwen27.down_proj` (K17408 N5120, plain) | 5,750.5 us | **2,435.8 us** | **2.36x** |
| `qwen27.down_proj` (K17408 N5120, residual) | 6,171.2 us | **2,917.7 us** | **2.12x** |
| `qwen27.gate_proj` (K5120 N17408, plain) | 2,840.1 us | **2,760.8 us** | **1.03x** |
| `llama70.down_proj` (K28672 N8192, plain) | 14,590.7 us | **6,752.2 us** | **2.16x** |
| `llama70.gate_proj` (K8192 N28672, plain) | 11,157.9 us | **6,172.7 us** | **1.81x** |

### C4 Decode Screen (`rows = 4`, `Nvfp4Atoms`)

| Shape (`rows = 4`) | `fp4_gemm` | `prepare+2x prepared` | `vector.atoms` (`StagedAtomsKernel`) | Winner |
| --- | --- | --- | --- | --- |
| `qwen27.gate_up` (K5120 N17408, 2x) | 485.2 us | 476.7 us | **459.4 us** | `vector.atoms` (`K <= 8192`) |
| `qwen27.down` (K17408 N5120) | **217.4 us** | — | 229.4 us | `fp4_gemm` (`K > 8192`) |
| `qwen27.lm_head` (K5120 N248320) | 3,211.1 us | — | **3,087.4 us** | `vector.atoms` (`K <= 8192`) |
| `llama70.gate_up` (K8192 N28672, 2x) | 1,251.4 us | 1,236.1 us | **1,145.7 us** | `vector.atoms` (`K <= 8192`) |
| `llama70.down` (K28672 N8192) | **636.0 us** | — | 1,105.9 us | `fp4_gemm` (`K > 8192`) |

### Negative Screens (not shipped)

- **Non-blockwise SM120 FP8 GEMM (`fp8_perrow`, `nv4sp-scr2`)**: 1.01–1.03x over
  blockwise `fp8_gemm` on Qwen3.8-27B's 4 ModelOpt FP8 shapes at 4,096 rows; reverted.
- **Direct NVFP4 quant (`F32ToUe4m3` without 5-point `ScaleError`, `nv4sp-check2`)**:
  combined with `kPer=1/3` regressed 8K prefill (`2,358 -> 2,241 tok/s`) and broke
  bit-identity with `llmp.nvfp4.gemm.cutlass`; reverted.

## 3. Changes (Shared Components / Kernels Only)

1. **`src/kernels/decode/fp4_gemm.cu` & `src/kernels/ggml/nvfp4_cutlass.cu`**:
   enable `max_swizzle_size = 8, AlongN` from `m >= kSwizzleRows` (`4096`, was `>`),
   and cache `DeviceOf()` per device in `fp4_gemm.cu`. Bit-identical (`relative_rms = 0`).
2. **`src/kernels/decode/implementations.cc`**: remove `Expansion::kTransientWorkspace`
   from `kFp4Gemm`, `kFp4GluGemm`, `kFp4GemmAdd`, `kPreparedFp4Gemm` (they quantize
   activations into scratch, matching `llmp.nvfp4.gemm.cutlass`, and never expand
   weights), admitting them at decode rows (`<= max_decode_rows`).
3. **`src/kernels/decode/products.h`**: lower `kFp4GluMinRows` from `128` to `4`
   (backed by `nv4bias`'s 1.09–1.23x screen at 4–32 rows on both 27B and 70B),
   enabling fused `fp4_glu_gemm` (with residual) at C4 decode.
4. **`src/kernels/common/nvfp4_gemm_band.h`** (+ callers in `implementations.cc`
   and `capabilities.cc`): `Nvfp4GemmMinRows(outputs, layout, k)` returns `5U`
   for `Layout::kScaleAtoms` with `k <= 8192`, routing C4 `gate`/`up`/`lm_head`
   to `StagedAtomsKernel` (`vector.nvfp4.scale_atoms`, F32 activations) while
   keeping `down_proj` (`K > 8192`) on `fp4_glu_gemm`.
5. **`tests/unit/decode_gpu_test.cc` & `tests/unit/decode_selected_products_test.cc`**:
   updated capability assertions for `kFp4Gemm` (`Expansion::kNone`) and
   `Nvfp4GemmMinRows(n, layout, 5120)`.

## 4. End-to-End Speed Results (`spark-b`, `--gpu`, page cache dropped per arm)

Refbuild `main` = `0a8cee3f` (`0198ef76ab98ba21`).

### Qwen3.8-27B NVFP4 (`q38-27b-nvfp4`, artifact `16271518...`)

Same-day vLLM v0.33.0 baseline (`nv4sp-gate1`, `spark-b`): 8K prefill `3,186.95`
(3,164.42–3,209.49, n=2), C1 `12.15`, C2 `23.38`, C4 `44.64` tok/s.
Alternated 3-round `new` vs `main` (`nv4sp-gate2`, `spark-b`; `main` batch n=2):

| Cell | `main` median (min–max) | `new` median (min–max) | `new / main` | `new / vLLM` | D-085 (>=0.909) |
| --- | --- | --- | --- | --- | --- |
| **8K prefill (tok/s)** | 2,110.56 (2,100.52–2,117.10) | **2,347.23** (2,345.20–2,363.64) | **1.112x** (disjoint) | **0.737x** | Misses (structural F32 activation tax) |
| **C1 decode (tok/s)** | 11.99 (11.98–11.99) | **11.97** (11.96–12.04) | 0.998x (overlap) | **0.985x** | **PASS** |
| **C2 decode (tok/s)** | 22.92 (22.90–22.94) | **22.91** (22.88–22.99) | 1.000x (overlap) | **0.980x** | **PASS** |
| **C4 decode (tok/s)** | 39.81 (39.79–39.84) | **41.34** (41.23–41.42) | **1.038x** (disjoint) | **0.926x** | **PASS** (was 0.892x) |

### Llama 3.3 70B NVFP4 (`llama33-70b-nvfp4`, artifact `75ad562e...`, `nv4sp-70b3`, `spark-b`)

| Cell | `main` | `new` | `new / main` |
| --- | --- | --- | --- |
| **8K prefill (tok/s)** | 795.06 (793.85–796.27) | **1,130.98** (1,120.35–1,141.60) | **1.422x** |
| **C1 decode (tok/s)** | 5.51 | **5.51** | 1.000x |
| **C2 decode (tok/s)** | 10.64 (`nv4p-final-b`) | **10.57** | 0.993x |
| **C4 decode (tok/s)** | 18.70 (`nv4p-final-b`) | **19.97** | **1.068x** |

## 5. Why 8K Prefill Still Trails vLLM (0.737x vs 0.909x)

After eliminating the 411 ms L2 swizzle thrash on `down_proj`, our 8K prefill
busy time is ~3,347 ms vs vLLM's ~2,548 ms (~800 ms gap). The remaining gap is
the graph IR's **F32 intermediate activations** (4 bytes/elem vs vLLM's BF16
2 bytes/elem):

- `gate`+`up` F32 output writes (570 MB/layer) + `QuantizeRowsOnePass` F32 reads
  (570 MB/layer) = ~71.8 GB extra DRAM traffic (+263 ms).
- `rms_norm_f32` (254 calls) + quantize reads = ~32 GB extra (+117 ms).
- FP8 GEMM F32 outputs + `down_proj` residual + full-attn F32 ops = ~90 GB extra
  (+330 ms).

Closing the remaining 0.737x -> >=0.909x 8K prefill gap requires BF16 activation
edges in `src/ir/` / `src/planner/` / `src/kernels/` (out of scope for this slice).
Therefore `qwen3.8-27b-nvfp4` now passes quality and **all decode cells (C1/C2/C4)**,
but is **not yet ready for approval** until 8K prefill reaches >=0.909x.

## 6. Verification

- `python3 tools/llmp_boundaries.py` (workstation): `923 files, 0 problem(s)`.
- `nv4sp-tests` (`spark-b`, `--gpu-functional`):
  - `fp4_gemm_gpu_test`: **8/8 passed** (0 skipped)
  - `decode_selected_products_test`: **26/26 passed** (0 skipped)
  - `decode_gpu_test`: **51/51 passed** (0 skipped)
  - `planner_test`: **150/150 passed** (0 skipped)
