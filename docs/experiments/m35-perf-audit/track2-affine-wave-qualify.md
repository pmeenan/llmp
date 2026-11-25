<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2: Shared `Encoding::kAffine` `Half1` PDL Overlap, L1+L2 Ring Cache & Direct Epilogue — `llama-3.3-70b-instruct-awq` D-142 Qualification (`8/8 faster`)

Date: 2026-11-25  
Host: `spark` (`spark-c4e2`, NVIDIA GB10 `sm_121a`) for `affine-wave-abba1` (`--gpu`); `spark-b` (`spark-56f5`) for microbench iteration and unit tests  
Baseline: `docs/experiments/m35-perf-audit/track2-awq-c2c4-qualify.md` (`awq-c2c4-abba1` on `b4ac6cda`, `llama-3.3-70b-instruct-awq` vs `vLLM v0.33.0`, 5/8 `faster`, 3/8 `unresolved`, `NOT_QUALIFIED`)  
Candidate: workstation `cross` build on branch `t3/affine-decode-wave-utilization` (generic shared path in `src/kernels/decode/decode_affine.cu`, zero per-model branches per D-107)

## Summary

Closed the remaining `~0.6 ms/step` decode margin on shared `Encoding::kAffine` (`Half1` single-part F16 tensor-core decode) and qualified `llama-3.3-70b-instruct-awq` at **`8/8 faster` (`QUALIFIED` under D-142)** against `vLLM v0.33.0` (`llmp-vllm-reference:20261103`) in an `n=4` interleaved ABBA run (`affine-wave-abba1`, `greedy_ok=true`, `cache_n_violations=0`, every block `4/4` strictly `> 1.002×` in every cell):

- `prefill_8k`: `1.0477×` → **`1.0428×`** (`faster`, `[1.0410, 1.0446]`)
- `decode_8k`: `1.0176×` (`unresolved`) → **`1.0211×`** (`faster`, `[1.0057, 1.0367]`, **`+0.35%`**)
- `c1_decode`: `1.0080×` → **`1.0115×`** (`faster`, `[1.0063, 1.0168]`, **`+0.35%`**)
- `c2_decode`: `1.0018×` (`unresolved`) → **`1.0054×`** (`faster`, `[1.0012, 1.0095]`, **`+0.36%`**)
- `c4_decode`: `1.0021×` (`unresolved`) → **`1.0052×`** (`faster`, `[1.0014, 1.0091]`, **`+0.31%`**)
- `c1_wall_tok_s`: `1.0146×` → **`1.0166×`** (`faster`, `[1.0110, 1.0222]`)
- `c2_wall_tok_s`: `1.0157×` → **`1.0172×`** (`faster`, `[1.0146, 1.0198]`)
- `c4_wall_tok_s`: `1.0258×` → **`1.0244×`** (`faster`, `[1.0216, 1.0271]`)

Updated `src/runtime/approvals.cc` (`llama-3.3-70b-instruct-awq` → `PerformanceStatus::kQualified`) and `docs/model-support.md`.

---

## 1. Root Cause & Changes Implemented (Generic Shared Path, D-107)

All changes land in `src/kernels/decode/decode_affine.cu` on the generic shared `Half1` / `kPrepared` decode paths (benefiting AWQ, F16 GPTQ, and W4A16 models alike):

1. **PDL stage-0 weight-load overlap with `AffinePrepareKernel`:**
   - In both `AffineVectorKernel` (`kPrepared`, `__CUDA_ARCH__ >= 900`) and `AffineClusterMultiHalf1Kernel`, split `issue()` into `issue_codes()` + `issue_prepared()`.
   - Because the immediately preceding kernel on the stream is always `AffinePrepareKernel` (which writes only `a.prepared`, never read-only model weights), issue stage-0 weight `cp.async.cg` (`issue_codes(0)`) and scale/zero-point loads (`load_groups(0)`) *before* `cudaGridDependencySynchronize()`, then issue `issue_prepared(0)` + `CpAsyncCommit()` after the PDL barrier. This hides `AffinePrepareKernel` latency (`~3.5 µs` × 4 projections/layer) behind the initial LPDDR5X weight fetch.
2. **L1+L2 caching for `prepared.parts` in `AffineClusterMultiHalf1Kernel`:**
   - Switched `prepared.parts` copies in `AffineClusterMultiHalf1Kernel` from `CpAsync16` (`cp.async.cg`, L2-only bypass) to `CpAsync16Ca` (`cp.async.ca`, L1+L2 cached), matching `AffineVectorKernel` and cutting L2 crossbar pressure on fused Q/K/V sibling projections (`llama.qkv` `rows=2` improved to `197.36 µs`, `rows=4` low `200.20 µs`).
3. **Direct register-to-output / register-to-cluster epilogue for `Half1`:**
   - Added a direct-register epilogue in `AffineVectorKernel` (for `Half1`, `!kGlu`, `kMt == 1`, `kNt == 1`, `split == 1`) and `AffineClusterMultiHalf1Kernel`, writing MMA accumulators directly from registers to `mine` (when `gridDim.y > 1`) or `a.y` (when `gridDim.y == 1`). Eliminates the `sums` SMEM roundtrip and saves one `__syncthreads()` per projection.
4. **Skip unused `ws_ready` zeroing in `AffinePrepareKernel<Half1>`:**
   - Guarded `to.ws_ready[i] = 0` with `if constexpr (!std::is_same_v<T, Half1>)` since `Half1` does not dispatch to `AffinePersistentVectorKernel`.

### Rejected Experiment (Measured on `spark-b` and Reverted)

- **Lock-free Stream-K (`AffineStreamKHalf1Kernel`, `grid=(96)` = 2 CTAs/SM, atomic arrival counter on `ws_ready[c_last]`):** Tested in `affine-wave-sk1` vs baseline `affine-wave-base` on `spark-b` (`llama.q_proj K8192 N8192`):
  - Baseline (`AffineVectorKernel<Half1>`, `grid=(128, 2)`): `157.90 / 161.35 / 161.52 µs` at `rows=1/2/4` (`220.8 / 216.1 / 215.9 GB/s`).
  - `AffineStreamKHalf1Kernel`: `159.50 / 160.78 / 161.64 µs` at `rows=1/2/4` (`0.99×–1.00×`, no gain because 64 CTAs on 32 SMs in wave 3 already saturate ~95% of GB10 LPDDR5X bandwidth, while Stream-K paid tile-transition pipeline drains and global partial reductions). Reverted before the final build.

---

## 2. Final Interleaved ABBA (`n=4`, `affine-wave-abba1`, `spark`, `--gpu`)

- **Job:** `affine-wave-abba1` (`spark`, `--gpu --timeout 11400`, log `/home/pmeenan/.local/share/llmp/jobs/affine-wave-abba1/log`)
- **Protocol:** `tools/fast_abba.py --mode swap --blocks 4 --repeats 1 --gen 128 --gen-long 256 --fail-fast 0.96 --slots 4 --cells 1,2,4 --prompt 1024 --depths 8192 --context 16384 --vllm-gpu-util 0.65`
- **Artifact:** `951cb3a26afa055c2d29374a53ebdc70c3d299a84e4e24676ba4572920189f5a` (`37.06 GiB`)
- **Reference:** `vLLM v0.33.0` (`llmp-vllm-reference:20261103`) on `/mnt/llm/checkpoints/hf/casperhansen/llama-3.3-70b-instruct-awq@64d255621f40b42adaf6d1f32a47e1d4534c0f14`
- **IDs:** `m3-reference-corpus.txt` (`7d73568f…`, 195,850 IDs)
- **Controls:** `blocks=4/4`, `greedy_ok=true`, `cache_n_violations=0`, page cache dropped before every arm.

| Cell | Phase | `llmp` mean ± std (tok/s) | `vLLM v0.33.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Block Ratios | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | --- |
| `prefill_8k` | prefill | 410.87 ± 0.82 | 394.01 ± 0.33 | **1.0428×** | [1.0410, 1.0446] | [1.0413, 1.0440, 1.0428, 1.0431] | 0.0027 | `faster` |
| `decode_8k` | decode | 5.62 ± 0.03 | 5.51 ± 0.03 | **1.0211×** | [1.0057, 1.0367] | [1.0331, 1.0249, 1.0117, 1.0147] | 0.0213 | `faster` |
| `c1_decode` | decode | 5.92 ± 0.03 | 5.85 ± 0.01 | **1.0115×** | [1.0063, 1.0168] | [1.0154, 1.0081, 1.0130, 1.0096] | 0.0074 | `faster` |
| `c2_decode` | decode | 11.57 ± 0.03 | 11.50 ± 0.03 | **1.0054×** | [1.0012, 1.0095] | [1.0072, 1.0077, 1.0022, 1.0044] | 0.0056 | `faster` |
| `c4_decode` | decode | 22.55 ± 0.06 | 22.43 ± 0.03 | **1.0052×** | [1.0014, 1.0091] | [1.0083, 1.0060, 1.0037, 1.0029] | 0.0054 | `faster` |
| `c1_wall_tok_s` | wall | 5.38 ± 0.03 | 5.29 ± 0.00 | **1.0166×** | [1.0110, 1.0222] | [1.0208, 1.0124, 1.0176, 1.0156] | 0.0084 | `faster` |
| `c2_wall_tok_s` | wall | 9.63 ± 0.02 | 9.46 ± 0.02 | **1.0172×** | [1.0146, 1.0198] | [1.0190, 1.0179, 1.0152, 1.0167] | 0.0038 | `faster` |
| `c4_wall_tok_s` | wall | 16.11 ± 0.03 | 15.73 ± 0.02 | **1.0244×** | [1.0216, 1.0271] | [1.0262, 1.0255, 1.0234, 1.0225] | 0.0037 | `faster` |

`parity_gate.py` verdict: **`QUALIFIED`** (**8/8 `faster`**, 0/8 `unresolved`, 0/8 `slower`).

---

## 3. Verification

- `clang-format --dry-run --Werror src/kernels/decode/decode_affine.cu src/runtime/approvals.cc`: **PASS**
- `python3 tools/llmp_boundaries.py`: **PASS** (`967 files, 0 problem(s)`)
- `python3 tools/llmp_headers.py`: **PASS**
- `git diff --check`: **PASS**
- `decode_gpu_test --gtest_filter="*Affine*"` (`spark-b`, `sm_121a`, `affine-wave-pdl1`): **17/17 PASS** (0 skipped, 0 failed)
- `approvals_test` & `planner_test` (`spark-b`, `--shared`, after `approvals.cc` update): **PASS**
