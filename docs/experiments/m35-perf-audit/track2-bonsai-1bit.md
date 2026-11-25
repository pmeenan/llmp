<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2: Bonsai 1-bit (`Q1_0`) & Ternary 2-bit (`PQ2_0`) Performance Optimization

Date: 2026-11-25  
Branch / Base: `t3/optimize-bonsai-1bit-2bit-perf` (base `da3b7369`, plus `Registry::kMaxImplementations` `512 -> 1024` matching `main` `3909e2b6`)  
Hosts: `spark-b` (`spark-56f5`, ABBA timing and microbenchmarks; `llmp-prism-cuda-reference:20261122` resident) and `spark` (`spark-c4e2`, `nsys` decode profiles and microbenchmarks)  
Reference: PrismML `llama.cpp` (`llmp-prism-cuda-reference:20261122`, `sha256:bf5cd44da736d1d349e3e92eaf01dfd1ab098003bea82eb375254e3abf88e48c`, `/app/llama-server -ngl 999 -fa on -ctk f16 -ctv f16`)  
Baseline: `track1-b8-bonsai-r2` (`docs/experiments/m35-perf-audit/track1-batch8-rerun.md`, `HEAD` `89d4fabc`)

## Summary Verdict (`track2-bonsai-abba6`, `spark-b`, `rc 0`)

| Model | Job ID (Host) | Log Path | `greedy_ok` | `timings.cache_n == 0` | `split_phases` | Key Delta vs `track1-b8-bonsai-r2` | `parity_gate.py` Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `bonsai-27b-q1_0` | `track2-bonsai-abba6` (`spark-b`, `speed 3/3`, `batch 3/3`) | `/home/pmeenan/.local/share/llmp/jobs/track2-bonsai-abba6/log` | **`true`** | `0` violations | `true` | `prefill_8k` `0.9804× -> 1.0125×` (**+3.3%**), `c2_decode` `0.9513× -> 1.0176×` (**+7.0%**), `c4_decode` `1.1446× -> 1.1642×`, `c2_wall` `0.9788× -> 1.0288×`; `c1_decode` `0.9822×` (`unresolved`), `c1_wall` `0.9873×` (`slower`) | **`NOT_QUALIFIED`** |
| `ternary-bonsai-27b-pq2_0` | `track2-bonsai-abba6` (`spark-b`, `speed 1/3`, `batch 0/3`) | `/home/pmeenan/.local/share/llmp/jobs/track2-bonsai-abba6/log` | **`true`** | `0` violations | `true` | `prefill_8k` `0.9955× -> 1.0045×` (**+0.9%**); `decode_8k` `0.9327× < 0.96` (`early_stop_block1`) | **`NOT_QUALIFIED (early_stop_block1)`** |

Neither model is marked `QUALIFIED` in `src/runtime/approvals.cc` or `docs/model-support.md`.

---

## 1. Decode Profiling (`track2-bonsai-prof7s2`, `spark`, `nsys`)

Both models are Qwen3.5-27B (64 layers: 48 GDN + 16 Full Attention, `K=5120`, `N_mlp=17408`, `vocab=248320`). GB10 `nsys` kernel-time breakdown (`/home/pmeenan/.local/share/llmp/jobs/track2-bonsai-prof7s2/log`):

- **`bonsai-27b-q1_0` (`C2` decode):** `Q1_0VectorQ8Kernel<2, 8>` `33.4%` + `Q1_0VectorGluQ8Kernel<2, 4>` `29.8%` = **`63.2%`** of total GPU time.
- **`ternary-bonsai-27b-pq2_0` (`C1` decode):** `Pq2_0VectorQ8Kernel<1, 1>` `44.5%` + `Pq2_0VectorGluQ8Kernel<1, 1>` `36.7%` = **`81.2%`** of total GPU time (`GdnColumnsKernel` `2.0%`, `QuantizeQ8_1Kernel` `1.6%`, `426` launches/token = `0.61 ms/tok`).
- **`ternary-bonsai-27b-pq2_0` (`C2` decode):** `Pq2_0VectorQ8Kernel<2, 4>` `40.1%` + `Pq2_0VectorGluQ8Kernel<2, 2>` `32.3%` = **`72.4%`** of total GPU time.

Root causes identified:
1. **`Q1_0` prefill (`Iq1DensePipeKernel`):** Each MMA lane converted the F16 block scale `d_raw` to BF16 on every `st` step and issued `8× LDS.U8` inside the `kk` loop.
2. **`Q1_0` & `PQ2_0` `C2`/`C4` decode (`decode_iq1.cu`):** Only `Cols == 1 && Outs == 1` used the coalesced `uint4` shared-memory weight loader. `Cols = 2, 4` fell back to uncoalesced 16-bit loads (`Q1_0`) or high-register `Outs=4` / `Outs=2` loops (`PQ2_0`).
3. **`PQ2_0` prefill dequant (`DequantRowsPq2_0Kernel`):** Stack-allocated `lut[4]` caused local-memory traffic during FP16 dequantization before cuBLAS GEMM.

---

## 2. Landed Shared-Path Changes (Zero Per-Model Branches, D-107)

1. **`src/kernels/decode/decode_iq1_pipe.cu` (`Q1_0` prefill dense pipe):**
   - Pre-convert `Q1_0` F16 block scale `d_raw` to BF16 once in the B-tile loader (`tid < 128`) instead of per-lane on every `st`.
   - Load 8 B-code bytes once per `st` via `uint2` (`LDS.64`) instead of `8× LDS.U8` inside the `kk` loop.
   - Branchless XOR `Q1PairBf16(bits2, pos_pair)` using 1 register instead of 2.
2. **`src/kernels/decode/decode_iq1.cu` (`Q1_0` & `PQ2_0` batched decode + `PQ2_0` dequant):**
   - Generalized the coalesced `uint4` shared-memory loader in `Q1_0VectorQ8Kernel`, `Q1_0VectorGluQ8Kernel`, `Pq2_0VectorQ8Kernel`, and `Pq2_0VectorGluQ8Kernel` from `Cols == 1 && Outs == 1` to `Cols <= 4 && Outs == 1`, reusing unpacked weights/masks across `t = 0..Cols-1` while keeping `Cols == 1` bit-identical.
   - `LaunchQ1_0VectorQ8`: selects `<2, 1>` for `rows == 2` when `a.w.k >= 8192U` (`down` projection), keeping `<2, 8>` for `K < 8192` and `<4, 8>` for `rows == 4`.
   - `LaunchQ1_0VectorGluQ8`: selects `<2, 1>` (`rows == 2`) and `<4, 1>` (`rows == 4`).
   - `LaunchPq2_0VectorQ8`: selects `<2, 1>` (`warps = 8`) for `rows == 2`, and `<4, 1>` for `rows == 4` when `outputs <= 128 || outputs >= 8192 || k >= 8192` (keeping `<4, 4>` for `attn_out`).
   - `LaunchPq2_0VectorGluQ8`: selects `<2, 1>` (`rows == 2`) and `<4, 1>` (`rows == 4`) with `smem[4][2][kTileBytes]`.
   - `DequantRowsPq2_0Kernel`: replaced stack `lut[4]` with branchless ternary selection (`neg/zero/pos/two`).
3. **`Registry::kMaxImplementations` (`512 -> 1024`, inherited from `main` `3909e2b6`):**
   - Already landed on `main` (`3909e2b6`), enabling `llmp-runtime` to start cleanly with `514+` registered implementations.

### Targeted GB10 Microbenchmark Progression (`spark-b` `prof2` vs `abba4`/`prof13`)

| Operator / Shape | Baseline (`prof2`) | After | Delta |
| --- | ---: | ---: | ---: |
| `Q1_0` prefill `dense_pipe` (Qwen3.5-27B shapes) | — | — | **+3.3% to +6.6%** |
| `Q1_0` `down` `rows=2` (`17408 -> 5120`) | `69.17 us` | `58.22 us` | **-15.8%** |
| `Q1_0` `mlp_glu` `rows=2` (`5120 -> 17408×2`) | `129.04 us` | `111.13–115.78 us` | **-10.3% to -13.9%** |
| `Q1_0` `mlp_glu` `rows=4` (`5120 -> 17408×2`) | `136.56 us` | `123.05–127.86 us` | **-6.4% to -9.9%** |
| `PQ2_0` `dequant_only` (`5120 -> 17408`, 2048 tok) | `968 us` | `941 us` | **-2.8%** |
| `PQ2_0` `qkv` `rows=2` | `66.87 us` | `59.48 us` | **-11.1%** |
| `PQ2_0` `attn_out` `rows=2` | `38.88 us` | `33.04 us` | **-15.0%** |
| `PQ2_0` `down` `rows=2` | `108.63 us` | `105.08 us` | **-3.3%** |
| `PQ2_0` `mlp_glu` `rows=2` | `230.49 us` | `205.25 us` | **-10.9%** |
| `PQ2_0` `qkv` `rows=4` | `69.64 us` | `64.90 us` | **-6.8%** |
| `PQ2_0` `down` `rows=4` | `111.98 us` | `106.30 us` | **-5.1%** |
| `PQ2_0` `mlp_glu` `rows=4` | `219.42 us` | `208.19 us` | **-5.1%** |

---

## 3. Final Fair-Control 2-Phase Dual-Resident ABBA (`track2-bonsai-abba6`, `spark-b`)

Protocol: `tools/fast_abba.py --mode dual --split-phases auto --blocks 3 --repeats 1 --gen 128 --gen-long 256 --context 10240 --max-context 10240 --batch-context 4096 --ref-batch-context 6144 --slots 4 --fail-fast 0.96 --ref-image llmp-prism-cuda-reference:20261122` (`m35-f17/ids/ids.i32`).

### 3.1 `bonsai-27b-q1_0` (`speed 3/3`, `batch 3/3`, `greedy_ok=true`, `cache_n_violations=0`)

- **Artifact:** `230937bea14f9e2ab3722375a0f0bc37feb33fc929565d523bab8a1549b7a5b0`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/prism-ml/Bonsai-27B-gguf@f10afb355f104535e3e3e98cf7ab7795c72bd292/Bonsai-27B-Q1_0.gguf` (`3.54 GiB`)

| Cell | Phase | `llmp` mean ± std (tok/s) | PrismML `llama.cpp` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | Baseline (`b8-r2`) | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `prefill_8k` | prefill | 1217.16 ± 14.85 | 1202.09 ± 14.34 | **1.0125×** | [0.9821, 1.0439] | 0.0231 | 0.9804× (`slower`) | `unresolved` |
| `decode_8k` | decode | 45.58 ± 0.55 | 45.24 ± 0.95 | **1.0076×** | [0.9327, 1.0886] | 0.0594 | 1.0118× | `unresolved` |
| `c1_decode` | decode | 49.56 ± 0.10 | 50.47 ± 1.03 | **0.9822×** | [0.9440, 1.0220] | 0.0287 | 0.9958× | `unresolved` |
| `c2_decode` | decode | 83.23 ± 0.56 | 81.80 ± 1.31 | **1.0176×** | [0.9834, 1.0531] | 0.0281 | 0.9513× (`early_stop`) | `unresolved` |
| `c4_decode` | decode | 133.56 ± 0.80 | 114.73 ± 1.98 | **1.1642×** | [1.1174, 1.2130] | 0.0348 | 1.1446× | `faster` |
| `c1_wall_tok_s` | wall | 37.02 ± 0.05 | 37.49 ± 0.21 | **0.9873×** | [0.9769, 0.9978] | 0.0084 | 1.0024× | `slower` |
| `c2_wall_tok_s` | wall | 53.36 ± 0.36 | 51.87 ± 0.44 | **1.0288×** | [0.9959, 1.0628] | 0.0266 | 0.9788× | `unresolved` |
| `c4_wall_tok_s` | wall | 70.29 ± 0.26 | 62.80 ± 0.36 | **1.1194×** | [1.1011, 1.1380] | 0.0139 | 1.0940× | `faster` |

`parity_gate.py` verdict: **`NOT_QUALIFIED`** (`6/8` cells `> 1.000×`; `c1_decode` `0.9822×` and `c1_wall_tok_s` `0.9873×` remain ~1.3–1.8% below `1.000×`, and 3-block t-CIs on `prefill_8k`/`decode_8k`/`c2_decode` span `1.000×`).

### 3.2 `ternary-bonsai-27b-pq2_0` (`speed 1/3`, `batch 0/3`, `greedy_ok=true`, `cache_n_violations=0`)

- **Artifact:** `3fc0288562cfa318c524ad554fb7cd11c59837d65713b4727827cf3496c0e63f`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/prism-ml/Ternary-Bonsai-27B-gguf@86e89f34c93201c3dfd5e5880fedb0022fc7e34d/Ternary-Bonsai-27B-PQ2_0.gguf` (`6.67 GiB`)

| Cell | Phase | `llmp` mean ± std (tok/s) | PrismML `llama.cpp` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | Baseline (`b8-r2`) | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `prefill_8k` | prefill | 1115.26 ± 0.85 | 1110.31 ± 17.63 | **1.0045×** | - | 0.0000 | 0.9955× | `unresolved` |
| `decode_8k` | decode | 27.38 ± 0.04 | 29.36 ± 0.12 | **0.9327×** | - | 0.0000 | 0.9611× (`slower`) | `unresolved` (`early_stop_block1`) |

`parity_gate.py` verdict: **`NOT_QUALIFIED (early_stop_block1)`** (`decode_8k` Block 1 `0.9327× < fail_fast 0.9600×`).

---

## 4. Tried & Reverted Experiments (Not in Final Tree)

1. **Sibling `kVectorMulti` for `Q1_0`/`PQ2_0` (`track2-bonsai-abba2`):** Matched only 16 full-attention K+V layers (0.5% of runtime; missed 48 GDN 4-sibling layers) and regressed decode via non-constant `MultiProjArgs`. Reverted.
2. **`__ldcs` streaming weight loads (`prof9`, `abba3`):** Faster on L2-resident microbench shapes, but regressed end-to-end GB10 `decode_8k` by `-4.4%` to `-5.7%` (`bonsai-27b-q1_0` `44.76 tok/s`, `ternary-bonsai-27b-pq2_0` `27.06 tok/s`) by bypassing L1 cache/coalescing. Reverted to `__ldg`.
3. **`Pq2DensePipe` in `decode_iq1_pipe.cu` (`abba4`):** 2× slower than `dequant_gemm` (`mlp 2048`: `12018 us` vs `6312 us`, `prefill_8k` `0.4912×`) due to register spills from the 4-entry LUT + `uint4` codes inside the MMA loop. Reverted.
4. **Software pipelining (`v0, v1` prefetch) in `Pq2_0VectorQ8Kernel<1,1>` / `Pq2_0VectorGluQ8Kernel<1,1>` (`prof6`, `prof10`, `abba4`):** Regressed `pq2_0 down rows=1` (`100.88 -> 104.64 us`) and `mlp_glu` (`214 -> 219 us`) due to register pressure. Reverted.
5. **Zero-smem `Pq2_0VectorQ8Kernel<1,4>` / `Pq2_0VectorGluQ8Kernel<1,2>` (`prof11b`):** Slower (`66.9 / 41.7 / 219.8 / 107.4 us`) than coalesced `uint4` smem `<1,1>`. Reverted.
6. **Coalesced `Pq2_0VectorQ8Kernel<1,2>` (`prof12`):** Slower (`67.1 / 40.8 / 108.0 us`) than `<1,1>` due to jumping between two rows every 272 B. Reverted.
7. **Single-launch coalesced direct-FP32 `Pq2_0VectorKernel` (`prof13`):** 2× slower than `dp4a` `vector_q8` (`123.7 vs 58.1 us` `qkv`, `217.5 vs 105.0 us` `down`) due to L1 bandwidth saturation from stride-128B `float4` reads. Reverted.
8. **`3× LDS.U32 + 2× __funnelshift_r` `LoadPq2CodesSmem` (`abba5`):** 2-way shared-memory bank conflicts regressed `pq2_0` `decode_8k` (`0.9327× -> 0.9222×`). Reverted to `qs16[0..3]`.

---

## 5. Remaining Gap Analysis & Next Steps

1. **`89d4fabc..da3b7369` C1 decode drift (~2–3%):** Even with bit-identical `Cols == 1` kernels, `bonsai-27b-q1_0` `c1_decode` shifted from `51.25` (`0.9958×`) to `49.56 tok/s` (`0.9822×`) and `ternary-bonsai-27b-pq2_0` `decode_8k` shifted from `28.30` (`0.9611×`) to `27.38 tok/s` (`0.9327×`). Bisecting commits between `89d4fabc` and `da3b7369` on Qwen3.5-27B C1 decode (graph/runner overhead or non-quant kernels such as GDN/norm) is the highest-leverage next step for both models.
2. **`PQ2_0` `C1` kernel architecture:** PrismML `llama.cpp` uses a dedicated `mul_mat_vec_pq2_0_ordered<1..4>` kernel rather than generic `mul_mat_vec_q`. Our `Pq2_0VectorQ8Kernel<1,1>` / `Pq2_0VectorGluQ8Kernel<1,1>` already achieve 226–261 GB/s on GB10 (near LPDDR5X saturation), while `QuantizeQ8_1Kernel<false>` adds `426` launches/token (`0.61 ms/tok`). Fusing Q8_1 quantization into the preceding RMSNorm/SiLU-mul or sharing one Q8_1 activation across sibling projections (4-way GDN QKVZ/BA and 3-way attention QKV) would save ~`0.4–0.5 ms/tok` (~1.2–1.5% on `PQ2_0`, ~2% on `Q1_0`), and inspecting PrismML's `mul_mat_vec_pq2_0_ordered` memory layout/warp mapping may unlock the remaining `PQ2_0` `C1` margin.

---

## 6. Local Verification (Workstation, RTX 3080 Ti under `hostlock shared`)

- `clang-format --dry-run --Werror` on all 6 modified C++/CUDA files: **PASS**
- `python3 tools/llmp_boundaries.py`: **PASS** (`967 files, 0 problem(s)`)
- `python3 tools/llmp_headers.py`: **PASS**
- `git diff --check`: **PASS**
- `build/native/tests/unit/decode_test`: **9/9 PASS**
- `build/native/tests/unit/decode_selected_products_test`: **27/27 PASS**
- `build/native/tests/unit/decode_gpu_test --gtest_filter="*Q1*:*Pq2*:*DequantGemm*"`: **2/2 PASS**
