<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2: Shared `Q1_0` Decode Optimization & `bonsai-27b-q1_0` D-142 Qualification

**Date:** 2026-11-26  
**Host:** `spark-b` (`spark-56f5`, NVIDIA DGX Spark GB10, `sm_121`)  
**Worktree / Branch:** `t3/optimize-q1-0-decode-bonsai` (base `706879cb`)  
**Candidate:** `llmp-runtime` (`cross` build, binary sha256 `14aa03be088781feddcc0e1dc5b5ba0544997b3bdb46dc1abb5912d7c12f3374`)  
**Reference:** PrismML `llama.cpp` (`prism-b12128-d7b2896`, `llmp-prism-cuda-reference:20261122@sha256:bf5cd44da736d1d349e3e92eaf01dfd1ab098003bea82eb375254e3abf88e48c`, `/app/llama-server`)  
**Qualification Job:** `track2-q1-abba4` (`--gpu` exclusive, ticket `4495`, `n=4` paired ABBA blocks, `rc 0`): `/home/pmeenan/.local/share/llmp/jobs/track2-q1-abba4/log`

## 1. Root-Cause Profiling (`nsys` Comparison)

Node-level CUDA graph `nsys` profiling on `spark-b` (`track2-q1-nsys1`, `track2-q1-nsys3`, and PrismML `track2-q1-nsys-prism`, `1K+64` C1 decode) isolated the ~0.6%–1.0% C1 decode deficit against PrismML to two generic causes in the shared `Q1_0` decode path:

1. **Redundant sibling `Q8_1` activation quantizations (176/433 = 40.6% of `QuantizeQ8_1Kernel<true>` launches/token):**
   Every sibling `Q1_0` projection sharing the same normalized activation (48 GDN 4-way siblings and 16 full-attention 3-way siblings) re-quantized the identical `F32` input row into `Q8_1`.
2. **1-warp-per-row `K % 4096 != 0` scalar tail & narrow-output occupancy (`+0.87 ms/tok` vs PrismML):**
   Per-shape `nsys` comparison against PrismML's `mul_mat_vec_q<Q1_0>` (`grid=(N,1,1), blk=(32,4,1)`) showed `llmp` beating PrismML on `N=5120` (`K=17408`/`6144`, `50.00 us` vs `53.28 us`, `-0.42 ms/tok`), while losing on every `K=5120` shape (`N=17408` GLU `+5.38 us`, `N=6144` `+4.59 us`, `N=10240` `+2.08 us`, `N=12288` `+3.10 us`, `N=248320` `+44.44 us`, `N=48` `+1.15 us`). At `K=5120` (`chunks=160`), 20% of `K` fell out of the 128-chunk coalesced `uint4` loop into uncoalesced 16-bit `__ldg` scalar loads, and narrow outputs (`N=48`, 96 calls/tok) launched only 48 warps across 48 SMs (1 warp/SM).

## 2. Generic Shared Optimizations (D-107)

All changes are generic to `DecoderId::kQ1_0Blocks` and the shared planner/IR/decode layers (zero per-model code):

1. **Shared `Q8_1` activation preparation (`shared_q8_inputs`):**
   - Added `ir::FusedKind::kPrepareQ8Rows` and `ir::FusedKind::kPreparedQ8Product` (`src/ir/op.h`, `src/ir/op_traits.inc`, `src/ir/infer.cc`), `Template::kPrepareQ8Rows` and `Template::kPreparedQ8Product` (`src/kernels/decode/launch.h`, `products.h/.cc`, `implementations.cc`, `selected_fp8_rows.h/.cc`, `selected_source.cc`, `selected_products.cc`), and planner rewrite `kSharedQ8` (`src/planner/pattern.cc`, `plan.cc`, `select.cc`, `src/execution/registry.cc`, `src/kernels/ggml/lower.cc`).
   - Verified via `track2-q1-nsys3`: `QuantizeQ8_1Kernel<true>` dropped from `433` to `257` launches/token (`-40.6%`), bit-identical to `kVectorQ8` (`DecodeGpuTest.Q1AndPq2VectorQ8MatchesQuantizedProductAndIsRowInvariant`).
2. **4-warp-per-row 256-chunk coalesced `Q1_0` single-row kernels (`src/kernels/decode/decode_iq1.cu`):**
   - Added `Q1_0VectorQ8RowKernel` (`__launch_bounds__(128)`, `1152 B` shared memory) and `Q1_0VectorGluQ8RowKernel` (`__launch_bounds__(128)`, `2304 B` shared memory), dispatched for `rows <= 1` (`grid=(outputs, 1, 1), blk=(128, 1, 1)`).
   - Loads up to `256` chunks (`64` `block_q1_0` blocks = `1152 B` = `72 uint4`s) per iteration in a single coalesced `uint4` burst with zero scalar tail for every `K % 1024 == 0` (`K=5120, 6144, 17408`), a single `__syncthreads()` for all `K <= 8192`, PDL overlap via `Q8PdlWait()`, and 4× higher SM warp occupancy on narrow outputs (`N <= 128`).
   - Marked `Q1_0` `kVectorQ8`, `kPreparedQ8Product`, and `kVectorGluQ8` as `row_invariant = false` in `src/kernels/decode/implementations.cc` (D-092 `exact_verify` routes to exact-F32 `kVector`; `rows >= 2` remains bit-identical across batch sizes; `PQ2_0` untouched).
   - Shrunk `smem[kVectorWarps]` to `smem[4]` in the 4-warp `Cols <= 4, Outs == 1` `Q1_0` kernels.

### Discarded Experiments
- **`cp.async.cg` + `L2::evict_first` (`track2-q1-micro1`):** regressed `Q1_0` by `+11%` to `+28%` on GB10 due to L1 bypass; reverted.
- **4-row strided `uint4` `<1, 4>` / `<1, 2>` (`track2-q1-abba2`):** improved L2-resident `K6144 N5120` by `-18.7%` (`10.50 -> 8.54 us`) but regressed DRAM-bound shapes by `+9%` to `+15%` due to 4-row strided DRAM accesses (`decode_8k` `0.8765×`); reverted.
- **Separate 32-chunk coalesced tail loop in 1-warp/row `<1, 1>` (`track2-q1-abba1`, `track2-q1-micro5`):** added register pressure and regressed `mlp_glu` (`+1.2%` to `+5.8%`); reverted in favor of 4-warp-per-row `Q1_0VectorQ8RowKernel` / `Q1_0VectorGluQ8RowKernel`.

## 3. D-142 Qualification Results (`bonsai-27b-q1_0`, `n=4`)

- **Job:** `track2-q1-abba4` (`/home/pmeenan/.local/share/llmp/jobs/track2-q1-abba4/log`)
- **Artifact:** `230937bea14f9e2ab3722375a0f0bc37feb33fc929565d523bab8a1549b7a5b0`
- **Checkpoint:** `/home/pmeenan/.local/share/llmp/models/prism-ml/Bonsai-27B-gguf@f10afb35/Bonsai-27B-Q1_0.gguf`
- **Controls:** `dual` mode (`3.54 GiB`), `split_phases=true`, `blocks=4/4`, `gen=128`, `gen_long=512`, `greedy_ok=true`, `cache_n_violations=0`, page-cache drop before run.
- **Verdict:** **`QUALIFIED`** (**8/8 `faster`**, `approvals.cc` updated to `PerformanceStatus::kQualified`).

| Cell | Phase | Baseline (`3774e76d`) | `llmp` (`track2-q1-abba4`) | PrismML (`track2-q1-abba4`) | Ratio (`llmp/ref`) | 95% CI | Spread | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `prefill_8k` (tok/s) | prefill | `1.0440×` | `1290.57 ± 3.73` | `1207.88 ± 8.54` | **`1.0685×`** | `[1.0574, 1.0797]` | `0.0145` | `faster` |
| `decode_8k` (tok/s) | decode | `0.9937×` (`slower`) | `47.89 ± 0.07` | `46.32 ± 0.53` | **`1.0339×`** | `[1.0180, 1.0500]` | `0.0216` | `faster` |
| `c1_decode` (tok/s) | decode | `0.9902×` (`unresolved`) | `52.43 ± 0.75` | `49.85 ± 0.86` | **`1.0519×`** | `[1.0301, 1.0743]` | `0.0331` | `faster` |
| `c2_decode` (tok/s) | decode | `1.0415×` | `83.11 ± 0.94` | `80.34 ± 1.47` | **`1.0345×`** | `[1.0175, 1.0519]` | `0.0229` | `faster` |
| `c4_decode` (tok/s) | decode | `1.1405×` | `132.57 ± 0.79` | `113.63 ± 1.88` | **`1.1668×`** | `[1.1573, 1.1764]` | `0.0132` | `faster` |
| `c1_wall_tok_s` | wall | `1.0072×` (`unresolved`) | `39.07 ± 0.41` | `37.15 ± 0.50` | **`1.0516×`** | `[1.0261, 1.0776]` | `0.0390` | `faster` |
| `c2_wall_tok_s` | wall | `1.0344×` | `54.23 ± 0.66` | `51.27 ± 0.66` | **`1.0578×`** | `[1.0418, 1.0739]` | `0.0218` | `faster` |
| `c4_wall_tok_s` | wall | `1.1112×` | `71.74 ± 0.37` | `62.21 ± 0.47` | **`1.1532×`** | `[1.1467, 1.1597]` | `0.0096` | `faster` |

- **Per-block ratios (`b0, b1, b2, b3`):**
  - `prefill_8k`: `[1.0790, 1.0650, 1.0655, 1.0645]`
  - `decode_8k`: `[1.0273, 1.0286, 1.0309, 1.0489]`
  - `c1_decode`: `[1.0666, 1.0564, 1.0335, 1.0515]`
  - `c2_decode`: `[1.0473, 1.0269, 1.0244, 1.0397]`
  - `c4_decode`: `[1.1631, 1.1753, 1.1621, 1.1669]`
  - `c1_wall_tok_s`: `[1.0734, 1.0514, 1.0344, 1.0474]`
  - `c2_wall_tok_s`: `[1.0638, 1.0523, 1.0466, 1.0685]`
  - `c4_wall_tok_s`: `[1.1585, 1.1514, 1.1489, 1.1540]`

## 4. `PQ2_0` Non-Regression & Unit Verification

- `Pq2_0*` kernels were not modified (`llmp_decode_templates --case q1_pq2 --rows 1` in `track2-q1-abba4`: `pq2_0 mlp_glu 214.06 vs 214.23 us`, `pq2_0 down 108.13 vs 103.22 us`).
- Workstation checks (`native`, RTX 3080 Ti `sm_86`): `DecodeSelectedProducts` (28/28, including `Q1SiblingProductsShareOneQuantization`), `DecodeGpuTest.Q1AndPq2VectorQ8MatchesQuantizedProductAndIsRowInvariant`, `PlannerTest` (174/174), `IrTest.EveryFusedKindAndCompositeDecomposes`, `ApprovalsTest`, `tools/llmp_boundaries.py` (0 problems), `tools/llmp_headers.py` (clean), and `clang-format --dry-run --Werror` (clean).
