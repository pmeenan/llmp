<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2: Q1_0 and PQ2_0 Shared Kernel Optimization Report (`bonsai-27b-q1_0` & `ternary-bonsai-27b-pq2_0`)

- **Date:** 2026-11-23
- **Target hardware:** NVIDIA DGX Spark GB10 (`sm_121a`, `spark-b`), with RTX 3080 Ti (`sm_86`) functional & microbenchmark cross-checks.
- **Comparator:** PrismML `llama.cpp` fork (`llmp-prism-cuda-reference:20261122`, image `sha256:bf5cd44da736d1d349e3e92eaf01dfd1ab098003bea82eb375254e3abf88e48c`, `/app/llama-server`).
- **Artifacts:**
  - `bonsai-27b-q1_0`: `230937bea14f9e2ab3722375a0f0bc37feb33fc929565d523bab8a1549b7a5b0` (`Bonsai-27B-Q1_0.gguf`)
  - `ternary-bonsai-27b-pq2_0`: `3fc0288562cfa318c524ad554fb7cd11c59837d65713b4727827cf3496c0e63f` (`Ternary-Bonsai-27B-PQ2_0.gguf`)

## 1. Shared Kernel Changes (D-107)

All changes live in the shared `src/kernels/decode/` module with zero model-specific paths:

1. **Zero-PRMT 4-way stride-4 `PQ2_0` activation packing & `dp4a` dot product** (`src/kernels/decode/decode_iq1.cu`):
   - `QuantizeQ8_1Kernel<false>` packs each 16-element half in stride-4 order (`{0,4,8,12}`, `{1,5,9,13}`, `{2,6,10,14}`, `{3,7,11,15}`) and emits `uint2{d8, sum_q}` (matching `Q1_0` metadata).
   - `Pq2Dot32` replaces 8× `__byte_perm` (`PRMT`) with `((w >> 2k) & kPq2Mask)` + `__dp4a` + `sumi - sum_q` (bit-exact `sum(q * (c - 1)) = sum(q * c) - sum(q)`).
2. **Coalesced `uint4` weight loading & hoisted activations for `PQ2_0` `Cols = 1, 2, 4`** (`src/kernels/decode/decode_iq1.cu`):
   - Eliminated the 20%–33% uncoalesced `LDG.U16` tail in `Cols == 1` (`PQ2_0`) via coalesced `uint4` 32-chunk remainder loops (`17 uint4`s for `PQ2_0`).
   - Added coalesced `uint4` shared-memory weight loaders and hoisted per-row activation loads (`a0[Cols]`, `a1[Cols]`, `d8[Cols]`, `sum_q[Cols]`) outside the output-row loop for `Cols <= 4` in `Pq2_0VectorQ8Kernel` and `Pq2_0VectorGluQ8Kernel`, and halved static shared memory (`smem[4]`) on `warps = 4` `Pq2_0VectorGluQ8Kernel` forms.
   - `Q1_0` decode kernels and launchers were reverted to baseline (`HEAD`) after `bench2` showed `Q1_0` decode regressions on `rows=4` (`0.857–0.897×`), `mlp_glu` (`0.902–0.989×`), and `attn_out` (`0.921–0.969×`), ensuring no regressed path ships (Rule 11).
3. **Fused on-the-fly BF16 MMA prefill kernel for `Q1_0`** (`src/kernels/decode/decode_iq1_pipe.cu`, wired in `src/kernels/decode/products.cc` and `src/kernels/decode/launch.h`):
   - `Iq1DensePipeKernel` streams packed `Q1_0` blocks (18 B / 128 weights) directly into shared memory alongside `cp.async.cg` BF16 activations and decodes BF16 pairs into registers right before `mma.sync.m16n8k16.row.col.f32.bf16.bf16.f32` (`128x128x64` 4-stage and `256x128x64` 2-stage).
   - Eliminates the full-weight DRAM dequantization write + cuBLAS read pass for `Q1_0` (`1.071×–1.235×` faster on GB10).
   - Per Rule 11, `LaunchIq1DensePipe` is dispatched only for `DecoderId::kQ1_0Blocks` at `rows >= 512U` (the measured winning `cp.async` regime; small-`M` `rows < 512` and `PQ2_0` stay on cuBLAS `DequantGemm`). Unused `PQ2_0` template instantiations were removed from `decode_iq1_pipe.cu`.
4. **Targeted microbenchmark suite** (`benchmarks/decode_templates.cc`):
   - Added `--case q1_pq2` covering 27B shapes (`qkv K5120 N10240`, `attn_out K6144 N5120`, `mlp_glu K5120 N17408`, `down K17408 N5120` at `rows=1,2,4` with 4 cold weight copies; prefill `rows=1024,2048`).

## 2. Targeted GB10 (`sm_121`) Microbenchmark Results

Measured back-to-back in exclusive `--gpu` job `track2-q1-pq2-gb10-bench2` on `spark-b` (`--case q1_pq2 --reps 16 --batches 5`):

### `Q1_0` Prefill (`Iq1DensePipeKernel` vs baseline `DequantGemm`)

| Shape | Rows | Baseline (us) | Optimized (us) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `q1_0 qkv K5120 N10240` | 1024 | 1946.28 | 1648.78 | **1.180×** |
| `q1_0 qkv K5120 N10240` | 2048 | 3467.00 | 3236.37 | **1.071×** |
| `q1_0 mlp K5120 N17408` | 1024 | 3197.10 | 2698.96 | **1.185×** |
| `q1_0 mlp K5120 N17408` | 2048 | 5533.52 | 5091.95 | **1.087×** |
| `q1_0 down K17408 N5120` | 1024 | 3671.81 | 3063.13 | **1.199×** |
| `q1_0 down K17408 N5120` | 2048 | 6796.39 | 5502.88 | **1.235×** |

### All 24 Decode Rows (`bench2`: `Q1_0` decode reverted to baseline after this run; `PQ2_0` decode kept)

| Shape | Rows | Candidate | Baseline (us) | R3 `bench2` (us) | Speedup | Final Status |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| `q1_0 qkv K5120 N10240` | 1 | `vector_q8` | 26.29 | 25.74 | 1.021× | reverted to baseline |
| `q1_0 qkv K5120 N10240` | 2 | `vector_q8` | 30.57 | 29.43 | 1.039× | reverted to baseline |
| `q1_0 qkv K5120 N10240` | 4 | `vector_q8` | 41.01 | 45.72 | 0.897× | reverted to baseline |
| `q1_0 attn_out K6144 N5120` | 1 | `vector_q8` | 10.07 | 10.39 | 0.969× | reverted to baseline |
| `q1_0 attn_out K6144 N5120` | 2 | `vector_q8` | 11.51 | 12.50 | 0.921× | reverted to baseline |
| `q1_0 attn_out K6144 N5120` | 4 | `vector_q8` | 19.85 | 19.23 | 1.032× | reverted to baseline |
| `q1_0 mlp_glu K5120 N17408` | 1 | `vector_glu_q8` | 114.34 | 121.46 | 0.941× | reverted to baseline |
| `q1_0 mlp_glu K5120 N17408` | 2 | `vector_glu_q8` | 128.58 | 142.56 | 0.902× | reverted to baseline |
| `q1_0 mlp_glu K5120 N17408` | 4 | `vector_glu_q8` | 136.72 | 138.20 | 0.989× | reverted to baseline |
| `q1_0 down K17408 N5120` | 1 | `vector_q8` | 59.05 | 58.89 | 1.003× | reverted to baseline |
| `q1_0 down K17408 N5120` | 2 | `vector_q8` | 69.99 | 67.36 | 1.039× | reverted to baseline |
| `q1_0 down K17408 N5120` | 4 | `vector_q8` | 73.23 | 85.49 | 0.857× | reverted to baseline |
| `pq2_0 qkv K5120 N10240` | 1 | `vector_q8` | 60.05 | 59.60 | **1.008×** | kept |
| `pq2_0 qkv K5120 N10240` | 2 | `vector_q8` | 69.20 | 67.10 | **1.031×** | kept |
| `pq2_0 qkv K5120 N10240` | 4 | `vector_q8` | 77.51 | 69.39 | **1.117×** | kept |
| `pq2_0 attn_out K6144 N5120` | 1 | `vector_q8` | 38.20 | 38.79 | 0.985× | kept |
| `pq2_0 attn_out K6144 N5120` | 2 | `vector_q8` | 47.26 | 39.65 | **1.192×** | kept |
| `pq2_0 attn_out K6144 N5120` | 4 | `vector_q8` | 55.81 | 39.21 | **1.423×** | kept |
| `pq2_0 mlp_glu K5120 N17408` | 1 | `vector_glu_q8` | 211.01 | 215.29 | 0.980× | kept (`warps=4` + `smem[4]`) |
| `pq2_0 mlp_glu K5120 N17408` | 2 | `vector_glu_q8` | 219.16 | 219.67 | 0.998× | kept |
| `pq2_0 mlp_glu K5120 N17408` | 4 | `vector_glu_q8` | 227.50 | 228.45 | 0.996× | kept |
| `pq2_0 down K17408 N5120` | 1 | `vector_q8` | 104.76 | 100.40 | **1.043×** | kept |
| `pq2_0 down K17408 N5120` | 2 | `vector_q8` | 136.95 | 109.07 | **1.256×** | kept |
| `pq2_0 down K17408 N5120` | 4 | `vector_q8` | 151.73 | 111.90 | **1.356×** | kept |

## 3. End-to-End Interleaved ABBA (`n=3` blocks) D-142 Gate on GB10

Evaluated via `tools/parity_gate.py` from exclusive `--gpu` job `track2-q1-pq2-abba3` on `spark-b` (`cache_n == 0` on all repeats, `greedy_ok == true` on all `llmp` cells):

### `bonsai-27b-q1_0` vs PrismML `llama.cpp` (`NOT_QUALIFIED` — 3 unresolved decode cells, 0 slower cells)

| Cell | Phase | Metric | N | Ratio | 95% CI | Spread | Status |
| --- | --- | --- | ---: | ---: | --- | ---: | --- |
| `8K_prefill` | prefill | throughput | 3 | **1.0035×** | `[1.0009, 1.0062]` | 0.0020 | **faster** (was `0.953×`) |
| `8K_decode` | decode | throughput | 3 | 1.0009× | `[0.9624, 1.0409]` | 0.0302 | unresolved |
| `1K_C1_decode` | decode | throughput | 3 | 0.9937× | `[0.9519, 1.0373]` | 0.0318 | unresolved |
| `1K_C1_wall` | wall | latency | 3 | 1.0054× | `[0.9786, 1.0329]` | 0.0209 | unresolved (was `0.970×`) |
| `1K_C2_decode` | decode | throughput | 3 | 0.9708× | `[0.9002, 1.0470]` | 0.0540 | unresolved |
| `1K_C2_wall` | wall | latency | 3 | 0.9806× | `[0.9408, 1.0221]` | 0.0314 | unresolved (was `0.942×`) |
| `1K_C4_decode` | decode | throughput | 3 | **1.1280×** | `[1.0693, 1.1899]` | 0.0483 | **faster** |
| `1K_C4_wall` | wall | latency | 3 | **1.0891×** | `[1.0582, 1.1208]` | 0.0247 | **faster** |

### `ternary-bonsai-27b-pq2_0` vs PrismML `llama.cpp` (`NOT_QUALIFIED` — C4 closed, ~3.9% C1/8K decode gap remains)

| Cell | Phase | Metric | N | Ratio | 95% CI | Spread | Status |
| --- | --- | --- | ---: | ---: | --- | ---: | --- |
| `8K_prefill` | prefill | throughput | 3 | **1.0295×** | `[1.0056, 1.0541]` | 0.0180 | **faster** |
| `8K_decode` | decode | throughput | 3 | 0.9610× | `[0.9437, 0.9785]` | 0.0139 | slower (was `0.956×`) |
| `1K_C1_decode` | decode | throughput | 3 | 0.9602× | `[0.9457, 0.9750]` | 0.0111 | slower (was `0.967×`) |
| `1K_C1_wall` | wall | latency | 3 | 0.9602× | `[0.9447, 0.9760]` | 0.0124 | slower |
| `1K_C2_decode` | decode | throughput | 3 | 0.9754× | `[0.9461, 1.0057]` | 0.0234 | unresolved (was `0.925×`, **+5.4%**) |
| `1K_C2_wall` | wall | latency | 3 | 0.9623× | `[0.9340, 0.9915]` | 0.0215 | slower |
| `1K_C4_decode` | decode | throughput | 3 | **1.0172×** | `[0.9960, 1.0389]` | 0.0164 | unresolved (was `0.899×`, **+13.1%**) |
| `1K_C4_wall` | wall | latency | 3 | **1.0003×** | `[0.9971, 1.0035]` | 0.0026 | unresolved |

## 4. Remaining Gap Analysis

- **`ternary-bonsai-27b-pq2_0` C1/8K decode (`~1.45 ms/tok`, 3.9%):** Identical constant overhead at both 1K C1 (`34.13 ms/tok` vs `32.63 ms/tok`) and 8K (`36.70 ms/tok` vs `35.27 ms/tok`). Next shared optimization levers:
  1. Sibling `QuantizeQ8_1Kernel` sharing across projections consuming the same normalized input (`ssm_in`/`ssm_z`/`ssm_ba` across 48 Gated DeltaNet layers and `q`/`k`/`v` across 16 attention layers) to cut ~96–128 extra kernel launches/token.
  2. Register-direct (zero-smem) `PQ2_0` single-row decode path to push DRAM utilization from ~86% (235 GB/s) to ~90%+ (248+ GB/s).
- **`bonsai-27b-q1_0` 1K C2 decode (`0.9708×`):** `Q1_0` at `rows=2` uses `<2, 2>` uncoalesced loads because the `<2, 4>` shared-memory path regressed `1K_C2_decode` to `0.9206×` (`track2-q1-pq2-r4-abba`). A zero-smem multi-row `Q1_0` loader or sibling Q8 sharing will lift C1/C2 cleanly past `1.02×`.

## 5. Verification & `spark-job` IDs

- **Unit tests:**
  - GB10 (`spark-b`, `track2-q1-pq2-gb10-bench2`, `track2-q1-pq2-r4-abba`): `DecodeGpuTest.DequantGemmMatchesTheExactProduct` (PASS), `DecodeGpuTest.Q1AndPq2VectorQ8MatchesQuantizedProductAndIsRowInvariant` (PASS, bit-exact `mismatches=0` & row-invariant), `decode_selected_products_test` (27/27 PASS).
  - RTX 3080 Ti (`sm_86`, native): `DecodeGpuTest.DequantGemmMatchesTheExactProduct` (PASS), `DecodeGpuTest.Q1AndPq2VectorQ8MatchesQuantizedProductAndIsRowInvariant` (PASS), `decode_selected_products_test` (27/27 PASS).
- **Static checks:** `clang-format`, `python3 tools/llmp_boundaries.py` (`953 files, 0 problem(s)`), `python3 tools/llmp_headers.py`, `git diff --check` — all PASS.
- **`spark-job` IDs on `spark-b` (`--owner track2-q1-pq2`):**
  - `track2-q1-pq2-gb10-bench1` (ticket 4099): Round 2 GB10 unit tests + baseline vs R2 microbenchmark.
  - `track2-q1-pq2-gb10-bench2` (ticket 4104): Round 3 GB10 unit tests (`decode_gpu_test` + `decode_selected_products_test`) + baseline vs R3 microbenchmark.
  - `track2-q1-pq2-abba1` (ticket 4108), `track2-q1-pq2-abba2` (ticket 4110): Failed startup diagnostics (missing FFmpeg `.so` and CUDA 13.2 `libcublas` path).
  - `track2-q1-pq2-abba3` (ticket 4112): Round 3 folded `n=3` interleaved ABBA D-142 gate on both models (`rc 0`).
  - `track2-q1-pq2-r4-abba` (ticket 4117): Round 4 GB10 unit tests + microbenchmark + folded `n=3` interleaved ABBA (`rc 0`; confirmed Round 3's `<2, 2>` / `warps=8` / pre-loop `Q8PdlWait` choices beat Round 4's regressions).
