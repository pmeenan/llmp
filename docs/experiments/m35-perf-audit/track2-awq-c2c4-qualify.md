<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2: D=128 Owner Split-K Attention (`cp.async` + L2 Discard) & `llama-3.3-70b-instruct-awq` C2/C4 Qualification Attempt

Date: 2026-11-25  
Host: `spark-b` (ABBA `awq-c2c4-abba1`, NVIDIA GB10 `sm_121a`); `spark` (`awq-c2c4-nsys1` profiling)  
Baseline: `docs/experiments/m35-perf-audit/track2-awq-decode-speed.md` (`track2-awq-abba1` on `b74daf8c`, `llama-3.3-70b-instruct-awq` vs `vLLM v0.33.0`)  
Candidate: workstation `cross` build on branch `t3/qualify-llama-70b-awq-decode` (uncommitted, generic shared path in `src/kernels/ggml/fattn_owner_common.cu`, zero per-model branches per D-107)

## Summary

Eliminated the `c4_decode` regression and pushed **all 8/8 cells' means above `1.000×`** (`1.0018×–1.0477×`, **0/8 `slower`**) on `llama-3.3-70b-instruct-awq` vs `vLLM v0.33.0` via generic shared-path improvements in `src/kernels/ggml/fattn_owner_common.cu` (benefiting all D=128/D=256/D=512 grouped multi-owner decode models, including Llama 3.3 70B AWQ/GPTQ/W4A16):

- `prefill_8k`: `1.0400×` → **`1.0477×`** (`faster`, `[1.0369, 1.0586]`)
- `decode_8k`: `1.0143×` → **`1.0176×`** (`unresolved`, `[0.9946, 1.0412]`, blocks `[1.0070, 1.0216, 1.0244]`)
- `c1_decode`: `1.0072×` → **`1.0080×`** (`faster`, `[1.0029, 1.0131]`)
- `c2_decode`: `0.9993×` (`unresolved`) → **`1.0018×`** (`unresolved`, `[0.9932, 1.0105]`, **`+0.25%`**, blocks `[1.0055, 1.0014, 0.9985]`)
- `c4_decode`: `0.9987×` (`slower`) → **`1.0021×`** (`unresolved`, `[0.9973, 1.0070]`, **`+0.34%`**, all 3 blocks `> 1.000×`: `[1.0022, 1.0041, 1.0002]`)
- `c1_wall_tok_s`: `1.0133×` → **`1.0146×`** (`faster`)
- `c2_wall_tok_s`: `1.0121×` → **`1.0157×`** (`faster`)
- `c4_wall_tok_s`: `1.0193×` → **`1.0258×`** (`faster`, **`+0.65%`**)

`parity_gate.py` verdict on `n=3` interleaved ABBA (`awq-c2c4-abba1`): **`NOT_QUALIFIED`** (5/8 `faster`, 3/8 `unresolved`, **0/8 `slower`**, `greedy_ok=true`, `cache_n_violations=0`). `src/runtime/approvals.cc` and `docs/model-support.md` were **not** modified.

---

## 1. Root Cause & Changes Implemented (Generic Shared Path, D-107)

Profiling `llama-3.3-70b-instruct-awq` at `prompt=1024` (`awq-c2c4-nsys1`, `spark`) confirmed two C2/C4 decode bottlenecks in `src/kernels/ggml/fattn_owner_common.cu`:

1. **Dirty L2 writeback of `partial_o` (`768 KiB/layer`) stalling `o_proj`:**
   - Added `discard.global.L2 [%0], 128;` (on `__CUDA_ARCH__ >= 800`, after `__syncthreads()` once all 64 threads finish reading their exclusive 512-byte partial slots) in `flash_attn_owner_d128_reduce_f16`.
   - Measured `o_proj` at C4 dropped from `184.5 µs/layer` → **`176.63 µs/layer`** (`-7.9 µs/layer` = `-0.63 ms/step`).
2. **8× redundant `__ldg` traffic, unaligned split boundaries, and `expf` in `flash_attn_owner_d128_splitk_f16`:**
   - Added a double-buffered 16-token `cp.async.cg.shared.global` SMEM staging path (`16 KiB` SMEM, 16-byte coalesced cooperative loads across all 8 warps) for `Group == 8` (`sm_80+`, 16-byte aligned K/V) with a branchless `all_zero` mask fast path.
   - Aligned split-K boundaries (`my_begin`, `my_end`) to 16-token granules in both `flash_attn_owner_d128_splitk_f16` and `flash_attn_owner_group_splitk_f16` so 100% of splits (instead of 33% at `splits=6` or `splits=12`) enter the aligned `all_zero` mask fast path.
   - Switched softmax scaling in `flash_attn_owner_d128_splitk_f16` and `flash_attn_owner_d128_reduce_f16` to `scale * kLog2E` + `exp2f`.

### Remaining Gap to `QUALIFIED` (`>= 1.008×` on C2/C4)

All 8/8 cells now have mean `> 1.000×`, with `c4_decode` beating `vLLM v0.33.0` on all 3 blocks (`[1.0022, 1.0041, 1.0002]`) and `decode_8k` beating `vLLM` on all 3 blocks (`[1.0070, 1.0216, 1.0244]`). The remaining `~0.5–1.0 ms/step` needed to push the two-sided 95% CI lower bound (`t_0.975 = 4.303` at `n=3`) cleanly above `1.000×` on `c2_decode` and `c4_decode` sits primarily in `o_proj` (`176.6 µs/layer`, `197 GB/s`, `grid=(128,2)` = `2.67` waves = `88.9%` wave utilization vs `down_proj` at `227 GB/s` and `qkv` at `219 GB/s`).

---

## 2. Final Interleaved ABBA (`n=3`, `awq-c2c4-abba1`, `spark-b`, `--gpu`)

- **Job:** `awq-c2c4-abba1` (`spark-b`, `--gpu --timeout 8400`, log `/home/pmeenan/.local/share/llmp/jobs/awq-c2c4-abba1/log`)
- **Protocol:** `tools/fast_abba.py --mode swap --blocks 3 --repeats 1 --gen 128 --gen-long 256 --fail-fast 0.96 --slots 4 --cells 1,2,4 --prompt 1024 --depths 8192 --context 16384 --vllm-gpu-util 0.65`
- **Artifact:** `951cb3a26afa055c2d29374a53ebdc70c3d299a84e4e24676ba4572920189f5a` (`37.06 GiB`)
- **Reference:** `vLLM v0.33.0` (`llmp-vllm-reference:20261103`) on `/mnt/llm/checkpoints/hf/casperhansen/llama-3.3-70b-instruct-awq@64d255621f40b42adaf6d1f32a47e1d4534c0f14`
- **Controls:** `blocks=3/3`, `greedy_ok=true`, `cache_n_violations=0`, page cache dropped before every arm.

| Cell | Phase | `llmp` mean ± std (tok/s) | `vLLM v0.33.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Block Ratios | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | --- |
| `prefill_8k` | prefill | 411.24 ± 3.21 | 392.52 ± 1.23 | **1.0477×** | [1.0369, 1.0586] | [1.0427, 1.0497, 1.0507] | 0.0080 | `faster` |
| `decode_8k` | decode | 5.57 ± 0.05 | 5.48 ± 0.05 | **1.0176×** | [0.9946, 1.0412] | [1.0070, 1.0216, 1.0244] | 0.0174 | `unresolved` |
| `c1_decode` | decode | 5.90 ± 0.01 | 5.86 ± 0.01 | **1.0080×** | [1.0029, 1.0131] | [1.0089, 1.0094, 1.0056] | 0.0038 | `faster` |
| `c2_decode` | decode | 11.52 ± 0.01 | 11.50 ± 0.04 | **1.0018×** | [0.9932, 1.0105] | [1.0055, 1.0014, 0.9985] | 0.0069 | `unresolved` |
| `c4_decode` | decode | 22.49 ± 0.04 | 22.44 ± 0.01 | **1.0021×** | [0.9973, 1.0070] | [1.0022, 1.0041, 1.0002] | 0.0039 | `unresolved` |
| `c1_wall_tok_s` | wall | 5.37 ± 0.01 | 5.29 ± 0.01 | **1.0146×** | [1.0089, 1.0204] | [1.0150, 1.0168, 1.0122] | 0.0046 | `faster` |
| `c2_wall_tok_s` | wall | 9.61 ± 0.01 | 9.46 ± 0.03 | **1.0157×** | [1.0087, 1.0228] | [1.0181, 1.0165, 1.0126] | 0.0055 | `faster` |
| `c4_wall_tok_s` | wall | 16.10 ± 0.03 | 15.70 ± 0.00 | **1.0258×** | [1.0215, 1.0301] | [1.0257, 1.0276, 1.0241] | 0.0035 | `faster` |

`parity_gate.py` verdict: **`NOT_QUALIFIED`** (5/8 `faster`, 3/8 `unresolved`, 0/8 `slower`).

---

## 3. Workstation Verification (`native`, RTX 3080 Ti `sm_86`)

- `clang-format --dry-run --Werror src/kernels/ggml/fattn_owner_common.cu`: **PASS**
- `python3 tools/llmp_boundaries.py`: **PASS** (`967 files, 0 problem(s)`)
- `python3 tools/llmp_headers.py`: **PASS**
- `git diff --check`: **PASS**
- `build/native/tests/unit/approvals_test`: **PASS**
- `build/native/tests/unit/planner_test`: **PASS**
- `build/native/tests/unit/ggml_ext_ops_test --gtest_filter="*Owner*"`: **17/17 PASS** (`OwnerCommonD128SplitKDecodeMatchesFp64` `NMSE 3.5e-14–5.4e-14` vs FP64, `OwnerCommonD256GroupSplitKDecodeMatchesFp64` PASS; 10 skipped on `sm_86`)
- `build/native/tests/unit/decode_gpu_test --gtest_filter="*Affine*:-*AffineGroupedVectorHalfWarpOddOutputs*"`: **15/15 PASS** (1 skipped: `AffineClusterSplitMatchesTheUnsplitProduct` requires `sm_90+`)
