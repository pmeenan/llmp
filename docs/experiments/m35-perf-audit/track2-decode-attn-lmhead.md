<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2 (Decode Attention, `owner_mask_range` & `lm_head`): Shared Batched Decode Optimization Report (D-142, 2026-11-24)

This report records the shared-kernel and executor optimizations, targeted GB10 kernel/operator microbenchmarks, unit/GPU test verification, and 3-block interleaved ABBA qualification under [D-142](../../decisions.md) on `spark` (NVIDIA GB10, `sm_121`, 48 SMs).

## 1. Shared Code Changes (D-107, Zero Model-Specific Code, Exact F32 Accumulation)

1. **Step-scoped `owner_mask_range` deduplication (`src/kernels/ggml/{ops_ext.h,executor.cc,fattn_owner.cu,fattn_owner_common.cu}`):**
   - Registered `FlashAttnOwnersScoped` (`kFlashAttnOwnersName`) and `FlashAttnOwnersCommonScoped` (`kFlashAttnOwnersCommonName`) with `PlanStepScoped` in `executor.cc`.
   - Keys on `(mask storage root, view_offs, nb[1], nb[3], cells, query_tiles, owners, columns, granule, partial)`.
   - Only the first layer sharing a mask launches `owner_mask_range` (or `flash_attn_mask_to_KV_max`) into the step-scoped buffer; subsequent layers read the precomputed range directly (`62 -> 2` launches/step on Gemma 3 27B; `80 -> 1` launch/step on Llama 3.3 70B), both eagerly and inside captured CUDA graphs.
2. **High-bandwidth Split-K FlashDecoding for `D=128` grouped decode (`src/kernels/ggml/fattn_owner_common.cu`):**
   - Added `flash_attn_owner_d128_splitk_f16<Group, Bounded>` and `flash_attn_owner_d128_reduce_f16<Group>` for `D=128`, `rows=1`, `softcap=0`, `sinks=nullptr` decode at GQA ratios divisible by 8, 4, or 2 (covering e.g. Llama 3.3 70B `64/8` GQA-8 and Gemma 3 27B `32/16` GQA-2, where group-1 MMA previously read each KV cell twice and wasted 7/8 of padded query columns).
   - Zero shared memory, zero `__syncthreads()`: each warp owns one query head of the group, issues 100%-coalesced 8-byte `uint2` `__ldg` loads (32 lanes × 8 B = 256 B = one full `D=128` F16 K/V row), pipelines 4 tokens per outer iteration with exact F32 online softmax, reads the step-scoped precomputed range buffer directly (eliminating per-CTA mask scans), and skips the reduce launch when `splits == 1`.
   - Also wired step-scoped precomputed range reads into `flash_attn_owner_group4_splitk_f16` (`D=256/512`, GQA-4).
3. **Generalized 128-bit vectorized `BF16` + `F16` GEMV (`src/kernels/ggml/{mmvq_rows.cu,validate.cc,capabilities.cc}`):**
   - Templatized `Bf16Vec128{OneRow,TwoRow}Kernel` into `Float16Vec128{OneRow,TwoRow}Kernel<WeightT, kRows, kBlockSize>` with `__ldg` loads, supporting both `GGML_TYPE_BF16` and `GGML_TYPE_F16` (`kFloat16VectorProduct`) for GB10 2–4 row decode (including F16 `lm_head` projections on AWQ/GPTQ checkpoints and BF16 `lm_head` projections on dense BF16 models) with 64-bit offsets and exact F32 accumulation.
4. **Tests (`tests/unit/ggml_ext_ops_test.cc`):**
   - Added `OwnerAttentionLayersShareMaskRange` (6-layer multi-mask sharing, eager + CUDA Graph capture & mask-change replay bit-identity), `OwnerCommonD128SplitKDecodeMatchesFp64` (`GQA=8`, `GQA=2`, `GQA=4` vs FP64 oracle, NMSE `~3e-14`), and `MulMatBf16VecF16MatchesReference` (`F16` `OneRow` & `TwoRow` vs FP64 oracle, NMSE `~7e-15`).

## 2. Targeted GB10 Kernel & Operator Microbenchmarks (`spark`, `--gpu`, `track2-attn-micro-tests`)

| Operator / Workload | Measurement (GB10, `sm_121`) | Comparison vs Baseline |
| --- | --- | --- |
| `owner_mask_range` Gemma 3 27B (`62 -> 2` launches) | `0.130 ms -> 0.005 ms` (warm L2); eliminates 60 launches/step | `~0.85 ms/step` saved in full 62-layer cold-cache decode |
| `owner_mask_range` Llama 3.3 70B (`80 -> 1` launch) | `0.164 ms -> 0.002 ms` (warm L2); eliminates 79 launches/step | `~0.5–1.0 ms/step` saved in full 80-layer decode |
| `d128_splitk` Llama 3.3 70B C4 (`GQA=8, 64/8, 4 owners, 1024 cells`) | **`87.8 µs/layer`** (`7.03 ms/step`, `191.0 GB/s`) | Down from `~100 µs/layer` (`8.5 ms/step`) MMA Stream-K (**`~1.0–1.5 ms/step`** faster) |
| `d128_splitk` Llama 3.3 70B C2 (`GQA=8, 2 owners, 1024 cells`) | **`47.4 µs/layer`** (`3.80 ms/step`, `176.8 GB/s`) | — |
| `d128_splitk` Gemma 3 27B C4 (`GQA=2, 32/16, 4 owners, 1024 cells`) | **`155.5 µs/layer`** (`215.8 GB/s`) | 2× less KV DRAM traffic vs Group-1 MMA |
| `lm_head` Llama 3.3 70B AWQ (`F16 8192 × 128256`, `M=1 / 2 / 4`) | **`8.667 / 8.685 / 9.002 ms`** (`242.4 / 242.0 / 233.4 GB/s`) | Down from `9.3 ms` `mul_mat_f` at `M=4` |
| `lm_head` Gemma 3 27B (`BF16 5376 × 256000`, `M=1 / 2 / 4`) | **`11.266 / 11.423 / 11.410 ms`** (`244.3 / 241.0 / 241.2 GB/s`) | Down from `11.563 ms` (pre-`__ldg`) and `12.16 ms` `mul_mat_f` |

## 3. End-to-End Interleaved ABBA Qualification (`tools/parity_gate.py`, `spark`, `--gpu`)

Ran 3 paired interleaved ABBA blocks on `gemma-3-27b-it-bf16` (artifact `208ef050…`, checkpoint `google/gemma-3-27b-it@005ad340`) against `vLLM v0.33.0` (`llmp-vllm-reference:20261103`) on `spark` (`track2-attn-abba-g3-r5` blocks 1–2: `a1 -> b1 -> b2 -> a2`, plus `track2-attn-abba-g3-b3` block 3: `a3p -> b3p`; explicit `posix_fadvise(DONTNEED)` cache drop before every arm):

### `gemma-3-27b-it-bf16` (`208ef050…`, `n=3`, `D-142 Parity Gate: QUALIFIED`)

| Cell | Phase | Metric | Native (`a1 / a2 / a3p`) | vLLM (`b1 / b2 / b3p`) | Ratio (geomean) | 95% CI | Spread | `greedy_ok` | D-142 Status |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| `8K_prefill` | prefill | tok/s | `1460.70 / 1473.95 / 1453.42` | `1428.77 / 1424.98 / 1422.58` | **`1.0261×`** | `[1.0086, 1.0440]` | `0.0127` | — | **`faster`** |
| `8K_decode` | decode | tok/s | `4.174 / 4.200 / 4.178` | `4.031 / 4.042 / 3.981` | **`1.0413×`** | `[1.0232, 1.0598]` | `0.0142` | — | **`faster`** |
| `1K_C1_prefill` | prefill | tok/s | `1373.97 / 1375.00 / 1352.98` | `1339.87 / 1340.08 / 1310.39` | **`1.0280×`** | `[1.0184, 1.0377]` | `0.0070` | — | **`faster`** |
| `1K_C1_decode` | decode | tok/s | `4.222 / 4.252 / 4.224` | `4.072 / 4.071 / 4.033` | **`1.0429×`** | `[1.0294, 1.0566]` | `0.0106` | `true` (all) | **`faster`** |
| `1K_C1_wall` | wall | s | `30.828 / 30.610 / 30.826` | `31.953 / 31.961 / 32.274` | **`1.0425×`** | `[1.0292, 1.0561]` | `0.0105` | — | **`faster`** |
| `1K_C2_decode` | decode | tok/s | `8.440 / 8.484 / 8.444` | `8.120 / 8.117 / 8.033` | **`1.0452×`** | `[1.0309, 1.0597]` | `0.0116` | `true` (all) | **`faster`** |
| `1K_C2_wall` | wall | s | `31.803 / 31.623 / 31.807` | `32.675 / 32.681 / 33.026` | **`1.0330×`** | `[1.0196, 1.0467]` | `0.0109` | — | **`faster`** |
| `1K_C4_decode` | decode | tok/s | `16.308 / 16.300 / 16.235` | `15.867 / 15.857 / 15.693` | **`1.0301×`** | `[1.0206, 1.0397]` | `0.0067` | `true` (all) | **`faster`** |
| `1K_C4_wall` | wall | s | `34.036 / 34.009 / 34.193` | `34.934 / 34.933 / 35.199` | **`1.0277×`** | `[1.0238, 1.0316]` | `0.0030` | — | **`faster`** |

- **`gemma-3-27b-it-bf16` is now D-142 `QUALIFIED` (9/9 `faster`, 0 `slower`, 0 `unresolved`, `greedy_ok=true`)**:
  - `1K_C4_decode` improved from `0.9926×` (`track2-bf16-abba-g3-v4`) to **`1.0301×`** (`+3.78%` relative gain); `1K_C4_wall` improved from `0.9897×` to **`1.0277×`** (`+3.84%`).
  - `1K_C2_decode` improved from `1.0195×` to **`1.0452×`** (`+2.52%`); `8K_prefill` improved from `0.9960×` to **`1.0261×`**.
  - Updated `src/runtime/approvals.cc` (`PerformanceStatus::kQualified`) and `docs/model-support.md`.
- **Follow-up:** `llama-3.3-70b-instruct-awq` directly benefits from all three shared optimizations (`~1.0–1.5 ms/step` from `d128_splitk` GQA-8 + `~0.5–1.0 ms/step` from `owner_mask_range` 80→1 + `~0.3 ms/step` from `F16` `Float16Vec128` `lm_head`); a dedicated 3-block ABBA on `llama-3.3-70b-instruct-awq` remains to be run once the remaining `~2 ms/step` affine/norm gap is closed.

## 4. Verification & Checks

- **Workstation `native` + RTX 3080 Ti (`hostlock shared`, `-j 6`):**
  - `planner_test --gtest_filter="*Bf16*:*Owner*:*EveryRegistered*"`: **17/17 PASSED**.
  - `spec_rows_test`: **11/11 PASSED**.
  - `ggml_ext_ops_test --gtest_filter="*Owner*:*Fa2Layers*:*Bf16*:*MulMatVec*"`: **20/20 PASSED** (10 GB10-only skipped), plus **3/3 PASSED** on the 3 new tests (`OwnerAttentionLayersShareMaskRange`, `OwnerCommonD128SplitKDecodeMatchesFp64`, `MulMatBf16VecF16MatchesReference`).
  - `approvals_test`: **PASSED**.
- **Workstation `cross` (`sm_121`, `-j 6`) + GB10 `spark` (`track2-attn-micro-tests`, `rc 0`):**
  - `planner_test`: **17/17 PASSED**; `spec_rows_test`: **11/11 PASSED**; `ggml_ext_ops_test` (including all 3 new tests + `CommonOwnerAttention*` + `Gemma3BoundedOwnerRoots*`): **10/10 PASSED** (0 skips).
- **Static checks (workstation):**
  - `git diff --check`, `python3 tools/llmp_boundaries.py` (955 files, 0 problems), `python3 tools/llmp_headers.py`, and SDK `clang-format --dry-run --Werror` on all modified C++/CUDA files: all **PASSED**.
