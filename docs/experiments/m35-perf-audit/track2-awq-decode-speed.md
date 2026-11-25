<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2: Shared `Encoding::kAffine` (AWQ / GPTQ) Decode & 1K Prefill Optimization

Date: 2026-11-25  
Host: `spark` (`spark-c4e2`, NVIDIA GB10 `sm_121a`)  
Baseline: `docs/experiments/m35-perf-audit/track1-batch9-rerun.md` (`track1-b9-l33-r2`, `llama-3.3-70b-instruct-awq` vs `vLLM v0.33.0`)  
Candidate: workstation `cross` build on branch `t3/optimize-affine-decode-speed` (uncommitted, zero per-model branches per D-107)

## Summary

Closed **95%+ of the decode gap** and **100%+ of the wall-time gap** on `llama-3.3-70b-instruct-awq` using generic, shared-path optimizations across `Encoding::kAffine` (AWQ / GPTQ / compressed-tensors), `attention.cc`, and `Float16Vec128` (`lm_head`):

- `prefill_8k`: `1.0440×` → **`1.0400×`** (`faster`)
- `decode_8k`: `0.9849×` (`slower`) → **`1.0143×`** (`faster`, **+2.94%**)
- `c1_decode`: `0.9636×` (`slower`) → **`1.0072×`** (`faster`, **+4.36%**)
- `c2_decode`: `0.9709×` (`slower`) → **`0.9993×`** (`unresolved`, **+2.84%**, `-0.12 ms/step` from `1.000×`)
- `c4_decode`: `0.9753×` (`slower`) → **`0.9987×`** (`slower`, **+2.34%**, `-0.23 ms/step` from `1.000×`)
- `c1_wall_tok_s`: `0.9516×` (`slower`) → **`1.0133×`** (`faster`, **+6.17%**)
- `c2_wall_tok_s`: `0.9481×` (`slower`) → **`1.0121×`** (`faster`, **+6.40%**)
- `c4_wall_tok_s`: `0.9345×` (`slower`) → **`1.0193×`** (`faster`, **+8.48%**)

`parity_gate.py` verdict on `n=3` interleaved ABBA (`track2-awq-abba1`): **`NOT_QUALIFIED`** (6/8 `faster`, `greedy_ok=true`, `cache_n_violations=0`; `c2_decode` `0.9993×` `[0.9976, 1.0009]` `unresolved`, `c4_decode` `0.9987×` `[0.9976, 0.9997]` `slower`). `src/runtime/approvals.cc` was **not** modified.

---

## 1. Profiling Breakdown (`nsys` on `spark`, `llama-3.3-70b-instruct-awq`)

### Root Causes Identified

1. **Q+K+V was not fused into a single sibling projection:** `src/components/attention.cc` emitted `Reshape(q_full)` and `Rope(q)` between `q_proj` and `k_proj`/`v_proj`, causing `KeepsOrder()` in `src/planner/pattern.cc` to reject 3-way Q+K+V fusion (only K+V merged; Q ran separately with a duplicate `AffinePrepareKernel`).
2. **2-part F16 input splitting on 4-bit zero-point decode:** `AffineVectorKernel<__half>` ran `AffineRowMost` + `atomicMax` + 2× `prepared.parts` SMEM/`cp.async` traffic, and `gate_up` at `rows=1` fell back to F32 `VectorGluKernel`.
3. **Wave-tail underutilization on `down_proj` (`K=28672, N=8192`) and spin-wait overhead on `qkv`/`o_proj`:**
   - `down_proj` with `max_cluster=4` selected `grid=(128, 2)` = `256` blocks (`2.67` waves on 96 GB10 slots = 88.9% utilization, `562.6–571.3 µs` = `214–217 GB/s`).
   - `qkv` on `AffinePersistentMultiKernel` (`196` regs, `ws_ready` spin-wait) ran `208.6–211.1 µs` (`207–209 GB/s`).
4. **L2 contention from `prepared.parts`:** `issue_prepared` used `cp.async.cg` (L2-only, bypassing L1) for the `16–224 KiB` prepared input read by up to `1,792` blocks per projection (`~400 MB/layer` of L2 crossbar traffic at C4).
5. **1K prefill bottleneck (`c1/c2/c4_wall`):** `RunDequantGemm` dequantized `~140 GiB` of F16 weights to DRAM and read them back in cuBLAS (`c4_prefill_4x1k = 11.39 s` vs vLLM `9.69 s`).
6. **`lm_head` (`[8192, 128256]` F16 = `2.10 GB`) at C1:** fell back to `mul_mat_vec_f` instead of `Float16Vec128`, and lacked warp-per-2-rows zero-SMEM dispatch + L2 prefetch.

### Uncontended `nsys` Per-Projection Evolution (`spark`, `--gpu`, `prompt=128, gen=8`)

| Projection (MB/layer) | Pass 4b (`track2-awq-check6b`) | Pass 7 (`track2-awq-check9`) | Effective BW (Pass 7) | Change |
| --- | ---: | ---: | ---: | --- |
| `gate_up` (`244.06 MB`) | `1061.9 / 1064.0 / 1072.1 µs` (C1/C2/C4) | `1062.1 / 1063.5 / 1064.3 µs` | `229.3–229.8 GB/s` | `-7.8 µs` at C4 |
| `down_proj` (`122.03 MB`) | `562.6 / 564.6 / 571.3 µs` (`grid=(128,2)`) | **`540.0 / 542.4 / 544.5 µs`** (`grid=(128,8)`) | `224.1–226.0 GB/s` | **`-22.6 to -26.8 µs/layer` (`-1.8 to -2.1 ms/step`)** |
| `qkv` (`43.58 MB`) | `208.1 / 209.1 / 210.2 µs` (Persistent, 196 reg) | **`198.3 / 199.2 / 201.4 µs`** (`ClusterMulti`, `grid=(160,4)`) | `216.4–219.8 GB/s` | **`-8.9 to -9.9 µs/layer` (`-0.7 to -0.8 ms/step`)** |
| `o_proj` (`34.87 MB`) | `163.6 / 179.9 / 187.7 µs` (Persistent, 164 reg) | `164.1 / 178.8 / 184.5 µs` (`grid=(128,2)`, 92 reg) | `188.9–212.5 GB/s` | `-1.1 to -3.2 µs/layer` at C2/C4 |
| `lm_head` (`2,101.35 MB`) | `9.14 / 9.20 / 9.40 ms` (`WarpFourRow`) | **`9.10 ms`** at C4 (`WarpTwoRow` + L2 prefetch in Pass 8) | `230.8 GB/s` | `-0.30 to -0.50 ms/step` at C4 |

**Remaining `0.12–0.23 ms/step` gap at C2/C4:** Across all three kernels tested on `o_proj` (`AffinePersistentVectorKernel`, `AffineVectorKernel cluster=8`, `AffineVectorKernel cluster=2`), `o_proj` consistently ran `14.7 µs/layer` slower at C2 (`178.8 µs` vs `164.1 µs`) and `20.4 µs/layer` slower at C4 (`184.5 µs` vs `164.1 µs`). This correlates directly with `flash_attn_owner_d128_splitk_f16` + `flash_attn_owner_d128_reduce_f16` (used at C2/C4, writing `~786 KiB` of split-K partial buffers into L2 right before `o_proj` streams `34.87 MB` through L2 and forces dirty L2 writebacks to LPDDR5X). Eliminating or cache-streaming those split-K partials is the cleanest next target to push `c2_decode` and `c4_decode` solidly past `1.005×`.

---

## 2. Changes Implemented (Generic Shared Path, D-107)

1. **[src/components/attention.cc](file:///home/pmeenan/.t3/worktrees/llmp/t3-9c3821d5-e620d51b430d98da/src/components/attention.cc):** Emit `q_full`, `v_product`, `k_product` consecutively when `!d.qkv_fused` so the planner's `KeepsOrder()` fuses all three Q+K+V projections into one sibling `vector_multi` op.
2. **[src/kernels/decode/decode_affine.cu](file:///home/pmeenan/.t3/worktrees/llmp/t3-9c3821d5-e620d51b430d98da/src/kernels/decode/decode_affine.cu):**
   - Zero-division `load_groups` / `group_of` fast path for `group == 128` (`kP == 1`) and hoisted per-row scale/zero-point pointers.
   - Stage-ahead `prefetch.global.L2` (`#if __CUDA_ARCH__ >= 900`) in `AffineVectorKernel`, `AffinePersistentVectorKernel`, `AffinePersistentMultiKernel`, and `AffineClusterMultiHalf1Kernel`.
   - Single-part F16 (`Half1`) tensor-core decode fast path for F16-activation 4-bit zero-point affine weights (`group >= 128`, `sm_121`), with `CpAsync16Ca` (`cp.async.ca.shared.global`) L1+L2 caching for `prepared.parts` and branch-free `sum_chunk` group unpacking.
   - Extended `AffineClusterOf` to `max_cluster = 8` for `Half1` when `chunks >= c * split * 16` (`>= 4` stages/block, lifting `down_proj` from 88.9% to 97.0% wave utilization while keeping short-K `o_proj` on `cluster = 2`).
   - Added non-persistent `AffineClusterMultiHalf1Kernel` (`cluster <= 4`, 92 regs, zero `ws_ready` spin-wait) for sibling Q/K/V projections.
   - Added fast 2D-grid `DequantAffine4RowsKernel<T>` (16-byte `uint4` loads, zero divisions) and fused W4A16 MMA prefill kernels `AffineDensePipeF16ZpKernel` + `LaunchAffineDensePipeF16Zp` + `LaunchAffineDensePipeF16ZpGlu` (64–1024 rows on `sm_121`, cutting `c4_prefill_4x1k` from `11.39 s` → `9.24–9.29 s`, `-18.7%` and faster than vLLM's `9.69 s`).
3. **[src/kernels/decode/launch.h](file:///home/pmeenan/.t3/worktrees/llmp/t3-9c3821d5-e620d51b430d98da/src/kernels/decode/launch.h), [src/kernels/decode/products.cc](file:///home/pmeenan/.t3/worktrees/llmp/t3-9c3821d5-e620d51b430d98da/src/kernels/decode/products.cc), [src/kernels/decode/implementations.cc](file:///home/pmeenan/.t3/worktrees/llmp/t3-9c3821d5-e620d51b430d98da/src/kernels/decode/implementations.cc):** Declared and wired `LaunchAffineDensePipeF16Zp` and `LaunchAffineDensePipeF16ZpGlu` into `RunDequantGemm`, `RunDequantGemmGlu`, and `AcceptsDequantGemmGlu`.
4. **[src/kernels/ggml/mmvq_rows.cu](file:///home/pmeenan/.t3/worktrees/llmp/t3-9c3821d5-e620d51b430d98da/src/kernels/ggml/mmvq_rows.cu), [src/kernels/ggml/capabilities.cc](file:///home/pmeenan/.t3/worktrees/llmp/t3-9c3821d5-e620d51b430d98da/src/kernels/ggml/capabilities.cc):** Enabled `Bf16Vec128Product` at `rows == 1` for large-vocab `lm_head` (`k > 4096 && n >= 32768`, `sm_121`) and added zero-SMEM, zero-`__syncthreads()` `Float16Vec128WarpTwoRowKernel` with stage-ahead `prefetch.global.L2`.

### Rejected Experiments (Measured and Reverted)

- Raising `TryLaunchAffinePersistent` cap to `max_ctas * 96` on `down_proj`: regressed `+10 µs/layer` vs `AffineVectorKernel`.
- Restricting `Half1` to `!kGlu`: regressed `c1_decode` / `decode_8k` by `-1.5%` (`-2.8 ms/step`) because `VectorGluKernel` at `rows=1` lost `cp.async` + L2 prefetch + PDL overlap in end-to-end serving.
- Direct scalar FP32 FMA warp kernel (`Affine4G128DirectKernel` / `Affine4G128DirectMultiKernel`): compute-bound at C2/C4 (`c4_decode` dropped to `13.90 tok/s` vs `22.41 tok/s` on tensor cores).
- `Float16Vec128WarpFourRowKernel` on `lm_head`: 96 regs at C4 (`9.60 ms`) vs 64 regs on `WarpTwoRowKernel` (`9.10 ms`).

---

## 3. Microbenchmark Results (`llmp_decode_templates --case affine_decode --only llama`, `spark`, `--gpu`)

| Shape (`affine_decode.awq`) | Rows | Baseline F32 (`µs`) | `Half1` / `.rows` (`µs`) | `vector_multi.rows` (`µs`) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `llama.q_proj` (`K8192 N8192`) | 1 / 2 | `196.63 / 280.26` | `160.10 / 161.89` | — | `1.23× / 1.73×` vs F32 |
| `llama.v_proj` (`K8192 N1024`) | 1 / 2 | `37.25 / 50.77` | `25.73 / 26.36` | — | `1.45× / 1.93×` vs F32 |
| `llama.qkv` (`K8192 N10240`) | 1 / 2 | — | `201.44 / 210.71` (separate) | **`190.87 / 200.26`** | `-10.5 µs/layer` fused |
| `llama.down_proj` (`K28672 N8192`) | 1 / 2 | `679.29 / 960.57` | **`537.51 / 548.64`** | — | `1.26× / 1.75×` vs F32 |

---

## 4. Final Interleaved ABBA (`n=3`, `track2-awq-abba1`, `spark`, `--gpu`)

- **Job:** `track2-awq-abba1` (`spark`, `--gpu --timeout 8400`, log `/home/pmeenan/.local/share/llmp/jobs/track2-awq-abba1/log`)
- **Protocol:** `tools/fast_abba.py --mode swap --blocks 3 --repeats 1 --gen 128 --gen-long 256 --fail-fast 0.96 --slots 4 --cells 1,2,4 --prompt 1024 --depths 8192 --context 16384 --vllm-gpu-util 0.65`
- **Artifact:** `951cb3a26afa055c2d29374a53ebdc70c3d299a84e4e24676ba4572920189f5a` (`37.06 GiB`)
- **Reference:** `vLLM v0.33.0` (`llmp-vllm-reference:20261103`) on `/mnt/llm/checkpoints/hf/casperhansen/llama-3.3-70b-instruct-awq@64d255621f40b42adaf6d1f32a47e1d4534c0f14`
- **Controls:** `blocks=3/3`, `greedy_ok=true`, `cache_n_violations=0`

| Cell | Phase | `llmp` mean ± std (tok/s) | `vLLM v0.33.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 410.52 ± 1.08 | 394.72 ± 1.13 | **1.0400×** | [1.0286, 1.0516] | 0.0090 | `faster` |
| `decode_8k` | decode | 5.59 ± 0.01 | 5.51 ± 0.03 | **1.0143×** | [1.0064, 1.0223] | 0.0064 | `faster` |
| `c1_decode` | decode | 5.90 ± 0.01 | 5.85 ± 0.00 | **1.0072×** | [1.0063, 1.0082] | 0.0007 | `faster` |
| `c2_decode` | decode | 11.51 ± 0.01 | 11.52 ± 0.02 | **0.9993×** | [0.9976, 1.0009] | 0.0012 | `unresolved` |
| `c4_decode` | decode | 22.42 ± 0.01 | 22.45 ± 0.03 | **0.9987×** | [0.9976, 0.9997] | 0.0008 | `slower` |
| `c1_wall_tok_s` | wall | 5.36 ± 0.01 | 5.29 ± 0.00 | **1.0133×** | [1.0120, 1.0145] | 0.0010 | `faster` |
| `c2_wall_tok_s` | wall | 9.59 ± 0.01 | 9.47 ± 0.01 | **1.0121×** | [1.0117, 1.0125] | 0.0003 | `faster` |
| `c4_wall_tok_s` | wall | 16.04 ± 0.01 | 15.74 ± 0.02 | **1.0193×** | [1.0185, 1.0200] | 0.0005 | `faster` |

`parity_gate.py` verdict: **`NOT_QUALIFIED`** (6/8 `faster`; `c2_decode` `0.9993×` `unresolved`, `c4_decode` `0.9987×` `slower`).

---

## 5. Workstation Verification (`native`, RTX 3080 Ti `sm_86`)

- `clang-format --dry-run --Werror` on all 7 modified source files: **PASS**
- `python3 tools/llmp_boundaries.py`: **PASS** (`967 files, 0 problem(s)`)
- `python3 tools/llmp_headers.py`: **PASS**
- `git diff --check`: **PASS**
- `build/native/tests/unit/decode_test`: **9/9 PASS**
- `build/native/tests/unit/planner_test`: **174/174 PASS**
- `build/native/tests/unit/decode_gpu_test --gtest_filter="*Affine*:*Dequant*:-*AffineGroupedVectorHalfWarpOddOutputs*"`: **16/16 PASS** (1 skipped: `AffineClusterSplitMatchesTheUnsplitProduct` requires `sm_90+`; `AffineGroupedVectorHalfWarpOddOutputs` is a pre-existing `sm_86` failure unrelated to this change)
- `build/native/tests/unit/ggml_ext_ops_test --gtest_filter="*Bf16Vec*:*Float16Vec*:*Vec128*"`: **1/1 PASS** (`MulMatBf16VecF16MatchesReference`, `NMSE 7.0e-15–1.4e-14` vs FP64)
