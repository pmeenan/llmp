<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# ORN-C4: Profile and close Ornith NVFP4 C4 decode gap to vLLM

Plan item Ornith/F2 ([plan.md](../../plan.md)). After `ORN-DEC` ([report](../m35-orn-dec/README.md)),
Ornith 1.5 35B-A3B NVFP4 (`e50b5176…`) decoded at 1.05x (C1), 1.04x (C2), and **0.94x** (C4:
167.4 against vLLM v0.33.0's 178.6 tok/s) on GB10. All profiling, builds, tests, and matched A/B
gates ran on `spark` (`spark-c4e2`, GB10, driver 580.178.04) against main (`e2d73800`) using the
F1/ORN-DEC harness (`1,024`-ID prompts from `~/.local/share/llmp/m35-f17/ids/ids.i32`, 128 tokens,
greedy, page cache dropped before every server start).

## 1. Per-kernel C4 decode profile (`ornc4-prof`, `spark`, `--gpu`, 127 decode steps)

The `plan.md` lead suspected `llmp.moe.gemv` per-(token, expert) reads at 4 tokens. Profiling
Ornith NVFP4 C4 (`12` slots, context `4,096`, `40` layers: `30` GDN + `10` full attention, `256`
experts, top-`8`, `ffn=512`, `width=2048`) under `nsys --cuda-graph-trace=node` showed the exact
23.35 ms/step GPU breakdown:

| Kernel | Calls / step | Total (127 steps) | Per-step | Avg / call | Effective BW / note |
| --- | --- | --- | --- | --- | --- |
| `llmp.moe.gemv` `Gemv<true>` (routed gate+up) | 40 | 836.3 ms | 6.59 ms | 164.6 us | ~229 GB/s (near GB10 DRAM ceiling) |
| `llmp.moe.gemv` `Gemv<false>` (routed down) | 40 | 374.3 ms | 2.95 ms | 73.7 us | ~256 GB/s (at DRAM ceiling + L2 hits) |
| `VectorOutsKernel<Fp8ScaledSplit, 4, 2, 1>` (`N=8192, K=2048`) | 40 | 401.4 ms | 3.16 ms | 79.0 us | 212 GB/s, 104 regs |
| `VectorKernel<Fp8ScaledSplit, 4>` (`N=2048, K=4096`, `o_proj`/`out_proj`) | 40 | 343.5 ms | 2.70 ms | 67.6 us | **124 GB/s** (`Blocks=128 < 160` fallback) |
| `GdnOwnersStepKernel<4, float>` | 30 | 194.2 ms | 1.53 ms | 51.0 us | ~330 GB/s (L2-boosted) |
| `VectorOutsKernel<Fp8ScaledSplit, 4, 2, 1>` (`N=4096, K=2048`) | 30 | 178.2 ms | 1.40 ms | 46.8 us | 180 GB/s, 104 regs |
| `VectorOutsKernel<Nvfp4Split, 4, 4, 1>` (`lm_head`) | 1 | 156.2 ms | 1.23 ms | 1,229.9 us | 232 GB/s |
| `VectorKernel<Nvfp4Split, 4>` (shared expert `gate`/`up`) | 80 | 97.0 ms | 0.76 ms | 9.6 us | 61 GB/s (`N=512, K=2048`) |
| `VectorKernel<Nvfp4Split, 4>` (shared expert `down`) | 40 | 49.3 ms | 0.39 ms | 9.7 us | 61 GB/s (`N=2048, K=512`) |
| `flash_attn_ext_f16` (10 full-attn layers) | 40 | 85.4 ms | 0.67 ms | 16.8 us | — |

Key findings from profiling and screening (`ornc4-prof`, `ornc4-prof2`, `ornc4-scr1`–`ornc4-scr6`):

1. **`llmp.moe.gemv` is already DRAM-bandwidth bound on Ornith C4.** At `256` experts and top-`8`,
   4 tokens share only ~4.6% of experts (uniform expectation) and L2 already absorbs repeats.
   Forcing `GemvExperts` (`LLMP_DIAGNOSTIC_MOE_GEMV_MAJOR_TOKENS=4`) was slower on Ornith C4 both
   before (383 vs 407 tok/s in `ornc4-prof`) and after reducing `GemvExperts` register pressure
   (`192 → 117–126` regs via `kMaxMatched=4`, `kTiles=1` for narrow grids, and shared-memory `x`
   quantization; 169.0 vs 169.6 tok/s in `ornc4-scr1`). Moving `x` quantization into shared memory
   in per-slot `Gemv` also regressed `Gemv` by ~3% (`164.6 → 169.8 us` in `ornc4-prof2`) because
   the `__syncthreads()` barrier delayed the first DRAM weight load; inline `x` quantization runs
   free in the shadow of the weight load.
2. **The real C4 bottleneck was `Fp8ScaledSplit` and narrow `N=2048` `VectorOutsKernel` dispatch
   (`src/kernels/decode/`):**
   - `Fp8ScaledSplit::Load` (`decoders.cuh`) executed 8 runtime 32-bit integer divisions/modulos
     and 16 software-branching `E4m3` decodes per segment instead of hardware `precision::E4m3x2`
     (`cvt.rn.f16x2.e4m3x2`).
   - `kVectorOutsMinBlocks = 160` (`templates.cuh`) forced all 40 layers of `o_proj`/`out_proj`
     (`Fp8ScaledSplit`, `N=2048, K=4096`, 128 blocks at 2 outputs/warp) and `shared down`
     (`Nvfp4Split`, `N=2048, K=512`) onto `VectorKernel` (124 GB/s and 61 GB/s).
   - `VectorOutsKernel` launched 8 warps/block (`kVectorWarps=8`), leaving `N=2048` at `Outs=4`
     with only 64 blocks on 48 SMs (wave-tail imbalance), and held `Values w[4]` (64 floats) live
     simultaneously.

## 2. Changes (shared kernels, 100% bit-identical)

- **[src/kernels/decode/decoders.cuh](../../../src/kernels/decode/decoders.cuh):**
  - Replaced software branching `E4m3` in `UnpackE4m3x4` with hardware `precision::E4m3x2`.
  - Added division-free fast paths in `Fp8ScaledSplit::Load` for per-tensor/per-projection scales
    and 128×128 block-scaled weights.
- **[src/kernels/decode/templates.cuh](../../../src/kernels/decode/templates.cuh):**
  - Added a low-register, hoisted-scale `Fp8ScaledSplit` `Depth == 1` path in `VectorOutsKernel`
    (retains packed `uint4 raw[Outs]` and unpacks 4 values per `x` `float4` chunk in the exact
    same `fmaf` order, bit-for-bit identical).
  - Updated `VectorOutsOf<Fp8ScaledSplit>(4, false)` from `{2, 1}` to `{4, 1}`, added
    `kVectorOutsMinBlocksCols4 = 128` (keeping `160` for `Cols == 2` so C2 does not regress), and
    sized `VectorOutsWarps<4>` to `2` warps/block for `N <= 2048` and `4` warps/block above.
- **[src/kernels/ggml/llmp_moe.cu](../../../src/kernels/ggml/llmp_moe.cu):**
  - Improved `GemvExperts` for 2–4 token waves (`kMaxMatched = 4` for `tokens <= 4`, shared-memory
    `x` quantization across warps/tiles, on-the-fly table decode per row, and `kTiles = 1` for
    narrow grids `grid.x <= 32`), dropping `GemvExperts` registers from `192` to `117–126` (2x
    occupancy) while keeping per-slot `Gemv` inline (no `__syncthreads()` before weight loads).

## 3. Operator-level and end-to-end results

### Per-kernel C4 speedup (`ornc4-prof` vs `ornc4-scr6`, `spark`, 127 steps)

| Kernel | Old avg | New avg | Speedup |
| --- | --- | --- | --- |
| `Fp8ScaledSplit` `o_proj`/`out_proj` (`N=2048, K=4096`, 40/step) | 67.6 us | **52.4 us** | **1.29x** |
| `Fp8ScaledSplit` (`N=8192, K=2048`, 40/step) | 79.0 us | **74.2 us** | **1.065x** |
| `Fp8ScaledSplit` (`N=4096, K=2048`, 30/step) | 46.8 us | **45.6 us** | **1.026x** |
| `Nvfp4Split` shared-expert `down` (`N=2048, K=512`, 40/step) | 9.7 us | **8.1 us** | **1.20x** |

### Matched 3-round A/B gate (`ornc4-gate1`, `spark`, `--gpu`, alternated, cache dropped per server)

| Cell | Old (`e2d73800`) min–med–max | New min–med–max | New / Old | Disjoint? | vs vLLM (`spark-b`) |
| --- | --- | --- | --- | --- | --- |
| **NVFP4 C1** | 80.70–81.01–81.09 | 80.96–80.98–81.38 | 1.000x | overlap | **1.041x** (vs 77.8) |
| **NVFP4 C2** | 122.47–122.49–122.76 | 122.87–123.10–123.39 | **1.005x** | **yes** | **1.053x** (vs 116.9) |
| **NVFP4 C4** | 166.84–167.90–168.36 | 174.50–174.82–174.86 | **1.041x** | **yes** | **0.979x** (was 0.94x; vs 178.6) |
| **NVFP4 8K prefill** | 7,285.6–7,295.3–7,357.3 | 7,269.4–7,323.0–7,345.1 | 1.004x | overlap | **0.976x** (vs 7,507) |
| **NVFP4 8K decode** | 76.43–76.57–76.64 | 76.57–76.58–77.01 | 1.000x | overlap | **1.017x** (vs 75.3) |

- **Bit-identical outputs:** `solo equal: [True, True, True, True]` on `OLD` vs `NEW` in `ornc4-scr6`
  (and confirmed across `ornc4-gate1`'s saved JSONs); `greedy_ok: true` in all 3 rounds of `ornc4-gate1`
  for C1, C2, and C4.
- **Scout NVFP4 (`c646a9c3…`):** attempted in `ornc4-gate1` and `ornc4-scout1`, but `llmp-runtime`
  refuses to serve that older artifact without a chat template (`tokenizer.json keeps no chat
  template and models.scout.chat_template is not set`).
- **Remaining 2.1% gap to vLLM at C4 (174.8 vs 178.6 tok/s, ~0.48 ms/step):** `Gemv<true>`
  (6.6 ms/step) and `Gemv<false>` (2.9 ms/step) are at ~228–256 GB/s (near GB10's LPDDR5X ceiling),
  and `o_proj`/`out_proj` (`52.4 us`, 160 GB/s) plus `shared gate`/`up` (`N=512`, `9.4 us`, 62 GB/s)
  account for the remaining ~0.5 ms/step (e.g., fusing `shared gate`+`up` via `VectorGlu` or W8A8
  FP8 GEMM at 4 rows).

## 4. Verification

- `qwen38_moe_test` (6/6 passed), `decode_selected_grouped_test` (11/11 passed), `decode_gpu_test`
  (51/51 passed) on `spark` (`ornc4-bld8`).
- `python3 tools/llmp_boundaries.py`: 923 files, 0 problems.
- `clang-format --dry-run --Werror` passed on all modified files.
