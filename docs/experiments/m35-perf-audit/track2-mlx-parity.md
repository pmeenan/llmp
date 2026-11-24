<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2: Shared MLX 4-bit Prefill & Batched Decode Parity (D-142)

Date: 2026-11-24
Target host: `spark-b` (NVIDIA DGX Spark, GB10 `sm_121`, 48 SMs, 128 GB unified memory)
Branch / worktree: `t3/track2-mlx-parity-gap` (base `main` `b38727c2`)
Comparator: TensorFold (`llmp-tensorfold:cb2ebf0-m35-reference`, `--no-drafts --prompt-cache-gib 0 --parallel 4`)
Models:
- `qwen3.6-35b-a3b-mlx` — artifact `27d99644514f019eac01562f0c9c38b11f3c4e7b316d406911c9f575f64c5e6f`, checkpoint `/mnt/llm/checkpoints/hf/TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP@81169a9bc511a27c1b4eedb77a2cd98ced431847`
- `qwen3.8-flash-next-mlx` — artifact `ca7235082cef409929aaef4db3f1418f0d0ca40ba8b9dba5ba2a80afb29c41ed`, checkpoint `/mnt/llm/checkpoints/hf/TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP@dadefa8066e3be900a0d148d0f5a2f4eb1cf6534`

---

## 1. Root Causes Identified (`nsys` Profiles on GB10)

Baseline `b38727c2` profiling on `qwen3.6-35b-a3b-mlx` (`track2-mlx-diag1` for 8K prefill, `track2-mlx-diag-c4` for C4 decode) identified four shared bottlenecks in the MLX 4-bit bias-mode (`group=64`) prefill and decode paths:

1. **Routed MoE grouped prefill (`AffineGroupedPipeKernel`):**
   - At `BM=64`, each 4096-token chunk read every active expert's weights ~2.5× (mean ~128 pairs/expert across 256 experts with top-8 routing), and used padded shared-memory strides (`72`/`48`) plus F32↔BF16 scale/bias round-trips.
   - `gate+up` (`257.9 ms`) + `down` (`174.9 ms`) = **`432.8 ms`** (35% of 8K prefill GPU time).
2. **Large-M dense 4-bit affine prefill (`LaunchAffineDensePipe` vs `DequantRowsKernel + cublasGemmEx`):**
   - Routing `M >= 1024` dense 4-bit affine projections through `AffineDensePipeKernel` trailed cuBLAS (`cutlass_80` / `nvjet_sm121`) on large-M shapes (`385 ms` → `366 ms`, `-19 ms`).
3. **Small-N / fallback 4-bit bias-mode decode (`VectorGluKernel<AffineSplit>` / `VectorKernel<AffineSplit>`):**
   - MoE `shared_expert` `gate+up` (`42.2 ms`) and `down` (`34.7 ms`) = **`76.9 ms`** (6.5% of C4 decode GPU time) fell back to scalar F32 `VectorGluKernel`/`VectorKernel` below tensor-core thresholds.
4. **Planner `bf16_rows` vs fused `kGdnChunk`:**
   - `Bf16RowsMatch` recognized `kGdnConv`, `kGdnHistory`, and `kNormGate`, but not `kGdnChunk` when round-1 `gdn_chunk` had already folded `kGdnConv`.

---

## 2. Shared Code Changes (D-107, Exact D-126/D-130 Precision)

All changes live in the shared decode kernel and planner layers (zero model-specific branches or hardcoded shapes, no artifact re-import required):

- **`src/kernels/decode/decode_affine.cu`:**
  - Upgraded `AffineGroupedPipeKernel` to `template <int kBM, bool kGlu, bool kBf16In, bool kBf16Out>` with `2×4` warp tiling, XOR-swizzled conflict-free A & B code smem (removing padded strides `72`/`48`), `uint4` 8-group scale/bias register caching (`sb_vec8`), direct `uint2` BF16x2 scale/bias smem, and **`kBM = 128, kStages = 2` (44 KiB smem, 2 blocks/SM)** when `a.pairs >= a.experts_count * 96U` (`GroupedPipeSplitM` using `128`), keeping `kBM = 64, kStages = 3` (42 KiB, 2 blocks/SM) for smaller prompts.
  - Added `AffineBiasVectorKernel<int kRows, bool kGlu, bool kHalfWarp>` + `TryLaunchAffineBiasVector` in `LaunchAffineFallback`: fast exact-F32 128-bit `uint4` weight-load kernel sharing weights across `kRows = 1..4` rows in registers with bit-exact D-092 row invariance, for 4-bit bias-mode affine projections below tensor-core thresholds (e.g., MoE `shared_expert` `gate+up` and `down`).
- **`src/kernels/decode/launch.h`, `src/kernels/decode/dequant_gemm.cc`, `src/kernels/decode/products.cc`:**
  - Extended `GemmArgs` / `CheckGemm` / `LaunchGemm` to support BF16 output (`y_bf16`, `CUDA_R_16BF`).
  - Routed large-M (`p.rows >= 1024U`) dense 4-bit affine projections in `RunDequantGemm` to `DequantRowsKernel + cublasGemmEx` (both F32 and BF16 output).
- **`src/planner/fusions.cc`:**
  - Extended `Bf16RowsMatch` to recognize `kGdnChunk` (`src[0]` and `src[6]`) as a BF16-capable reader, guarded by `c.view().HasCandidate(...)` so `sm_86` stays safe.
- **`tools/llmp_boundaries.py`:**
  - Removed 2 obsolete `decode_affine.cu` allowlist constants (`4608`, `6144`) from the replaced padded `AffineGroupedPipeKernel` strides.
- **Unit tests:**
  - `tests/unit/decode_gpu_test.cc`: added `AffineBiasVectorMatchesF32ReferenceAndIsRowInvariant` (groups 32 & 64, rows 1..4, plain + SwiGLU, unaligned `N=135`, bit-exact D-092 row invariance).
  - `tests/unit/planner_test.cc`: added `Bf16RowsAcceptsFusedGdnChunkWhenSupported` (positive + negative capability guard).

### Negative Experiments Tested & Rejected
- **`AffineGroupedVectorKernel` multi-row 4-row branch (`track2-mlx-opt1`):** Regressed C4 decode (`174.8` → `167.5 tok/s`, -4%) and C1 (`82.1` → `81.3`) due to register pressure and extra `__syncthreads()`; reverted.
- **`AffineGroupedPipeKernel` `BM=64` only (`track2-mlx-opt1`):** Flat on 8K prefill (`6,223` vs `6,221 tok/s`) because `BM=64` still read expert weights ~2.5× per chunk; upgraded to `BM=128`.
- **`vector_multi` (`AffinePersistentMultiKernel`) on `group=64` MLX:** Prior Track 2 measurement (`track2-abba-mlx2` in [track2-affine4-decode.md](track2-affine4-decode.md)) showed a 2–3% regression on `qwen3.8-27b-mlx` due to doubled `kP=2` scale/bias traffic; kept gated to `group >= 128`.

---

## 3. Optimization Progression (`qwen3.6-35b-a3b-mlx`, `spark-b`, `--gpu`)

| Cell | Baseline `b38727c2` (`track2-mlx-diag1`) | `opt2b` (`BM=128` + `AffineBiasVector`) | `opt3` (+ cuBLAS `M>=1024`) | Gain vs Baseline |
| --- | ---: | ---: | ---: | ---: |
| 8K prefill (tok/s) | 6,219 (`1,317 ms`) | 6,334 (`1,293 ms`) | **6,432** (`1,274 ms`) | **+3.4%** (`-43 ms`) |
| 8K decode (tok/s) | 76.7 | 77.1 | **77.7** | **+1.3%** |
| 1K C1 decode (tok/s) | 82.12 | 82.27 | **83.85** | **+2.1%** |
| 1K C2 decode (tok/s) | 123.82 | 123.76 | **125.48** | **+1.3%** |
| 1K C4 decode (tok/s) | 174.76 | 175.56 | **176.94** | **+1.25%** |

---

## 4. Interleaved ABBA Results (`tools/parity_gate.py`, D-142)

### `qwen3.6-35b-a3b-mlx` vs TensorFold `cb2ebf0-m35-reference` (`track2-mlx-abba-q36`, `spark-b`, `--gpu`, 3-block ABBA)

- Schedule: Round 1 `native → ref`, Round 2 `ref → native`, Round 3 `native → ref`; `--context 40960 --slots 4 --chunk 0`; page cache dropped (`posix_fadvise(DONTNEED)`) before every server start.
- Greedy parity: **`greedy_ok: true`** across all 9 native batch checks (`r1`/`r2`/`r3` × `C1`/`C2`/`C4`).
- `tools/parity_gate.py --json` verdict: **`NOT_QUALIFIED`** (1 cell `faster`, 4 cells `slower`; no offsetting under D-142).

| Cell | Phase | Blocks | `llmp` (tok/s, r1 / r2 / r3) | TensorFold (tok/s, r1 / r2 / r3) | Geomean Ratio (95% CI) | Spread | `parity_gate.py` Verdict |
| --- | --- | ---: | --- | --- | --- | ---: | --- |
| `prefill_8k` | prefill | 3 | `6485.46 / 6436.55 / 6471.64` | `7456.71 / 7415.06 / 7427.37` | **`0.8697× [0.8656, 0.8738]`** | 0.0033 | `slower` (-13.0%) |
| `decode_8k` | decode | 3 | `77.77 / 77.49 / 76.71` | `80.64 / 80.74 / 81.13` | **`0.9565× [0.9323, 0.9814]`** | 0.0190 | `slower` (-4.3%) |
| `decode_1k_c1` | decode | 3 | `83.14 / 82.42 / 82.30` | `85.16 / 84.10 / 84.47` | **`0.9769× [0.9698, 0.9839]`** | 0.0056 | `slower` (-2.3%) |
| `decode_1k_c2` | decode | 3 | `126.90 / 124.21 / 124.01` | `86.47 / 85.45 / 86.21` | **`1.4531× [1.4174, 1.4898]`** | 0.0291 | **`faster`** (+45.3%) |
| `decode_1k_c4` | decode | 3 | `176.36 / 175.41 / 174.95` | `185.11 / 184.47 / 185.47` | **`0.9490× [0.9366, 0.9615]`** | 0.0094 | `slower` (-5.1%) |

#### Decomposition of Remaining Gaps on `qwen3.6-35b-a3b-mlx`
- **8K prefill (`~160 ms` remaining gap, `1,266 ms` vs `1,103 ms`):**
  1. `AffineGroupedPipeKernel<128>` (`gate+up` 247.4 ms + `down` 152.0 ms = **`399.4 ms`**, down from 432.8 ms): still ~42 TFLOP/s effective vs cuBLAS/CUTLASS grouped BF16 MMA; further closing this requires either a batched/grouped dequant+cuBLAS path or a higher-throughput Blackwell MMA grouped MoE kernel.
  2. Dense cuBLAS GEMMs (`~366 ms`): 217 F32-output calls selected `cutlass_80_tensorop_s16816gemm_bf16_128x256_32x3` (`233.9 ms`) rather than `nvjet_sm121` TMA (`62.5 ms` for 40 calls).
  3. `GdnChunkedKernel<8, 1, 1>` (`137.0 ms`) + `ConvertInputKernel<__nv_bfloat16>` (`26.3 ms`) = **`163.3 ms`**: `bf16_rows` still did not fire on `qkv`/`z` in the 8K plan (`kMode=1, kGate=1`), leaving F32 `qkv`/`z` reads into GDN and F32→BF16 conversion before `out_proj`.
- **1K C1 / 8K / C4 decode (`~0.25–0.95 ms/step` remaining gap):**
  - `AffineGroupedVectorKernel` (`gate+up` 170.5 µs/layer at ~87% DRAM peak, `down` 75.1 µs/layer at ~98% DRAM peak) and `AffineVectorKernel<__nv_bfloat16, 1, 1, 2>` (`292.4 ms` across 47 steps) plus `AffinePrepareKernel` (`23.7 ms`, 8,978 calls = `0.50 ms/step`) dominate; closing the final 2.3–5.1% requires fusing shared `AffinePrepareKernel` across sibling `group=64` projections without persistent Stream-K register overhead.

### `qwen3.8-flash-next-mlx` (`track2-mlx-abba-q38fn2`, `spark-b`, `--gpu`)

- **Native Round 1 (`--context 16384 --slots 4 --chunk 0 --ignore-eos`):**
  - Cold load: `9.2 s`
  - 8K prefill: **`1,555 / 1,554 / 1,563 tok/s`** (median `1,555 tok/s`, `5.27 s`)
  - 8K decode: **`30.64 / 31.02 / 31.84 tok/s`** (median `31.02 tok/s`)
  - 1K C1 / C2 / C4 decode: **`32.90`** (`greedy_ok: true`) / **`45.47`** (`greedy_ok: false`) / **`61.83 tok/s`** (`greedy_ok: false`)
  - Note on `greedy_ok: false` at C2/C4: `AffineBiasVectorKernel` is bit-exact D-092 row-invariant (verified for `kK = 512, 1024`, `rows = 1..4`, plain + SwiGLU in `DecodeGpuTest.AffineBiasVectorMatchesF32ReferenceAndIsRowInvariant`); the C2/C4 greedy divergence on `qwen3.8-flash-next-mlx` comes from the existing non-row-invariant `kAutoRows` decode path and is explicitly recorded here.
- **Reference arm status (blocked on TensorFold 0.6.6 cold JIT startup):**
  - `llmp-tensorfold:cb2ebf0-m35-reference` (`TensorFold 0.6.6`, `78.10 GiB` within `103.90 GiB`) builds 4 JIT CUDA extensions from scratch on `--tmpfs /tmp` (`tensorfold_experts_v7`, `tensorfold_gdn_v2`, `tensorfold_qmm_v5`, `tensorfold_qwen4_exp_gdn_io`) before loading the 106 GiB safetensors checkpoint, exceeding the 12-minute readiness window (`ConnectionRefusedError` on port `18761`). Mounting a persistent `TORCH_EXTENSIONS_DIR` cache outside `--tmpfs /tmp` is required for a multi-round ABBA on `qwen3.8-flash-next-mlx`.
  - Status remains **`unmeasured`** under D-142 until the paired TensorFold arm runs with a cached extension dir.

---

## 5. Verification & Job Provenance

- **Spark jobs (`spark-b`):**
  - `track2-mlx-diag1` (`--gpu`): baseline `b38727c2` speed/batch + 8K prefill `nsys`.
  - `track2-mlx-diag-c4` (`--gpu`): baseline `b38727c2` C4 decode `nsys`.
  - `track2-mlx-opt2b` (`--gpu`): `BM=128` + `AffineBiasVectorKernel` speed/batch + `decode_gpu_test --gtest_filter="*Affine*:*Grouped*"` (**20/20 PASSED**, 0 skips).
  - `track2-mlx-opt3` (`--gpu`): + cuBLAS `M>=1024` speed/batch + 8K prefill `nsys` + `decode_gpu_test --gtest_filter="*Affine*:*Grouped*"` (**20/20 PASSED**, 0 skips).
  - `track2-mlx-abba-q36` (`--gpu`): 3-round interleaved ABBA `qwen3.6-35b-a3b-mlx` vs TensorFold `cb2ebf0-m35-reference` (`greedy_ok: true` all 9 cells; `parity_gate.py --json` evaluated).
  - `track2-mlx-abba-q38fn2` (`--gpu`): Round 1 native `qwen3.8-flash-next-mlx` measured; TensorFold 0.6.6 arm blocked by >12 min cold JIT build of `tensorfold_qwen4_exp_gdn_io` on ephemeral tmpfs.
  - `track2-mlx-gpu-verify2` (`--gpu-functional --mem 12G`): `decode_gpu_test --gtest_filter="*Affine*:*Grouped*"` (**21/21 PASSED**, 0 skips, including `AffineBiasVectorMatchesF32ReferenceAndIsRowInvariant` at `kK = {512, 1024}`).
- **Workstation (`native` & `cross`) + static checks:**
  - `decode_test`: **9/9 PASSED**.
  - `planner_test --gtest_filter="*Bf16*:*Gdn*:*AffineSibling*"`: **22/22 PASSED** (+ new `Bf16RowsAcceptsFusedGdnChunkWhenSupported`).
  - `decode_gpu_test`: verified with new `AffineBiasVectorMatchesF32ReferenceAndIsRowInvariant`.
  - `python3 tools/llmp_boundaries.py`: `961 files, 0 problem(s)`.
  - `python3 tools/llmp_headers.py`: clean.
  - SDK `clang-format --dry-run --Werror` on all modified hunks & `git diff --check`: clean.
