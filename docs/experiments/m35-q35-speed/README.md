<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Q35-SPEED: Qwen3.5-4B NVFP4 GGUF Approval & Qwen3.6-35B-A3B MLX MoE Speed

**Date:** 2026-11-23  
**Base tree:** `main` at `2605504b`  
**Hosts:** `spark` (timing, quality, nsys, GPU tests) and `spark-b` (artifact sync & full-store `approvals_models_test`)

---

## Part A: `Qwen3.5-4B NVFP4 GGUF` Approval (`qwen3.5-4b-nvfp4-gguf`)

- **Checkpoint:** `FreedomAISVR/Qwen3.5-4B-NVFP4-GGUF@fb9f8b9ec432e38872ec9d9707183642cf885ad6` (`qwen3.5-4b-nvfp4.gguf`, 2,543,899,424 B)
- **Published v1 Artifact (synced to `spark` and `spark-b`):** `d73a66cd906c35d80bbb634ffa8a29b4e0b7f9e7c8f7ef8a2b42ece63162a519`
- **Spec digest:** `5e42f65156693af4ed21da417295cb5ff842c485ed8a2eec75dd631fff5042bc`
- **Inventory digest:** `63ce59456678dc15a778d844b81670cc12a6845f29da7e973a5e42e29a04f439` (426 tensors; folds `gdn.value_heads_tiled`, `norm.plus_one`, `ssm.a_neg_exp`)
- **Quality:** Passed BF16 truth gate in [F17](../m35-f17-qwen35/README.md) and [Q35-DQ](../m35-q35dq/README.md) (closer to `Qwen/Qwen3.5-4B@851bf6e8` BF16 truth than `llama-server` on every metric across short & depth).
- **4-Slot Contamination (`q35sp-base3`, `spark`, 4 × 255 targets):** `max_abs_nll_diff_per_slot = [0.0, 0.0, 0.0, 0.0]` → **`0.0` (PASS)**.
- **D-085 Speed Gate (`q35sp-base3`, `spark`, `--gpu`, ticket 3914, 3 alternated ABBA rounds, page cache dropped per arm, `context=40960, slots=4`):**

| Cell (median [min–max]) | `llmp-runtime` (`d73a66cd…`) | `llama-server` v0.6.0 | Ratio (`nat / ref`) | D-085 (`>= 0.909`) |
| --- | ---: | ---: | ---: | :---: |
| 8K prefill (tok/s, n=9) | **5,989.13** [5,937.85–6,044.07] | 5,164.82 [5,129.95–5,173.32] | **1.160x** | **PASS** |
| 8K decode (tok/s, n=9) | **71.78** [71.44–72.42] | 73.78 [70.68–74.34] | **0.973x** | **PASS** |
| 1K C1 decode (tok/s, n=3) | **78.20** [77.87–78.34] | 73.45 [71.61–73.75] | **1.065x** | **PASS** |
| 1K C2 decode (tok/s, n=3) | **137.68** [136.75–138.10] | 124.62 [123.63–126.06] | **1.105x** | **PASS** |
| 1K C4 decode (tok/s, n=3) | **228.07** [228.04–228.16] | 201.27 [200.32–204.15] | **1.133x** | **PASS** |

All 9 native C1/C2/C4 runs passed `greedy_ok: true` (`llama-server` failed `greedy_ok` at C4 on 2 of 3 rounds). Approved in `src/runtime/approvals.cc` and `tests/unit/data/v1_frozen/v1-ids.json` as `qwen3.5-4b-nvfp4-gguf` (envelope: context `10,240`, `4` slots); verified on `spark-b` via `q35sp-bappr1` (`approvals_test` 6/6, `approvals_models_test` 2/2).

---

## Part B: `Qwen3.6-35B-A3B MLX` MoE Decode & Prefill Speed (`27d99644…`)

- **Checkpoint:** `TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP@81169a9bc511a27c1b4eedb77a2cd98ced431847`
- **Artifact (`spark`):** `27d99644514f019eac01562f0c9c38b11f3c4e7b316d406911c9f575f64c5e6f`
- **Comparator:** `llmp-tensorfold:cb2ebf0-m35-reference` (`--context 40960 --no-drafts --prompt-cache-gib 0 --parallel 4`)

### Shared Changes (D-107, MoE Grouped Paths Only)
1. **`GroupedVectorKernel` (`src/kernels/decode/templates.cuh`) & `GroupedVectorRows` (`src/kernels/decode/launch.h`):**
   - Upgraded generic `GroupedVectorKernel` to 8 warps/block × 2 outputs/warp (16 outputs/block), added `GroupedVectorGluKernel` for fused `gate + up + SwiGLU` at 1–4 decode tokens, and generalized `GroupedVectorRows(kAffineSplit, k)` from `k == 2048` to `k >= 512 && k % 64 == 0` (covering MoE `down` projections, which previously fell back to 16-row `TileKernel<AffineSplit, 16>` because Q35-C9's benchmark did not compact active experts).
   - Declared `llmp.decode.grouped_glu.affine.split.rows` (`by_rows = true`, `1..4` rows) in `implementations.cc`, `products.cc`, and `selected_grouped.cc`.
2. **`AffineGroupedVectorKernel<kGlu, kHalfWarp>` (`src/kernels/decode/decode_affine.cu`):**
   - Specialized 4-bit bias-mode affine grouped vector kernel for 1–4 decode rows using 128-bit (`uint4`, 32-weight) loads, streaming 2 `float4`s at a time for low register pressure, factored `s * dot(q, x) + b * sum(x)` sharing `x` and `sum(x)` across `gate + up` (`kGlu`) or 2 adjacent output rows (`!kGlu`), and 16-lane half-warps at `K == 512`.
3. **`AffineGroupedPipeKernel` (`src/kernels/decode/decode_affine.cu`):**
   - Added `__launch_bounds__(kAfPipeThreads, 2)` for 2 blocks/SM occupancy on `sm_121`.

### D-085 Speed Gate (`q35sp-mlx3`, `spark`, `--gpu`, ticket 3958, 3 alternated ABBA rounds)

| Cell (median [min–max]) | Baseline `2605504b` (`q35sp-base3`) | `Q35-SPEED` (`q35sp-mlx3`) | TensorFold `cb2ebf05` | Ratio (`nat / ref`) | D-085 (`>= 0.909`) |
| --- | ---: | ---: | ---: | ---: | :---: |
| 8K prefill (tok/s, n=9) | 6,108.50 | **6,147.70** [6,098.63–6,223.26] | 7,324.15 [7,310.42–7,377.56] | **0.839x** | FAIL |
| 8K decode (tok/s, n=9) | 78.99 | **80.49** [79.97–81.64] | 79.75 [68.48–81.29] | **1.009x** | **PASS** |
| 1K C1 decode (tok/s, n=3) | 84.03 | **86.48** [86.42–87.12] | 84.86 [84.21–85.16] | **1.019x** | **PASS** |
| 1K C2 decode (tok/s, n=3) | 111.86 | **119.25** [118.03–120.29] | 86.31 [85.08–86.71] | **1.382x** | **PASS** |
| 1K C4 decode (tok/s, n=3) | 152.31 | **166.66** [165.21–167.32] | 184.23 [183.13–186.81] | **0.905x** (+9.4%) | FAIL (0.4% shy) |

All 9 native batch cells passed `greedy_ok: true`.

### Quality & 4-Slot Contamination (`q35sp-qual2`, `spark`, `--gpu-functional --mem 40G`, ticket 3962)
*(The 6 `logits.py compare` JSONs below were computed post-hoc on the saved `q35sp-qual2` dumps against F17's BF16 truth and TensorFold reference JSONLs.)*
- `short-c512` vs BF16 truth: `mean |dNLL| = 0.311700`, `hard = 91`, `PPL = +2.8989%` (vs TensorFold: `0.073491`, `4` hard, `-0.4547%`) — bit-identical to `Q35-MLX-PF4`.
- `short-c4` (exercising `AffineGroupedVectorKernel`) vs BF16 truth: `mean |dNLL| = 0.316672`, `hard = 92`, `PPL = +2.9005%` (vs TensorFold: `0.068249`, `2` hard, `-0.4531%`).
- `depth-c512` vs BF16 truth: `mean |dNLL| = 0.344602`, `hard = 1,212`, `PPL = +5.3904%` (vs TensorFold: `0.072851`, `21` hard, `+0.0233%`).
- 4-slot contamination (`4 × 255` targets): `max_abs_nll_diff = 0.0` (`[0.0, 0.0, 0.0, 0.0]`, **PASS**).

### Diagnosis of Remaining 35B Gaps (Open)
1. **C4 decode (`0.905x`, 0.4% below `0.909x`):** `q35sp-diag1` nsys census showed `lm_head` (`248,044 × 2,048` 4-bit affine) running dense `AffineVectorKernel<__half, 1, 1, 2, false, true, 1>` at **`3.90 ms/step`** (~65 GB/s vs ~1.10 ms bandwidth floor = **2.8 ms/step** dense gap, shared with `F12-MLX-SPEED`). Once dense `AffineVectorKernel` is optimized, C4 will clear `1.0x`.
2. **8K prefill (`0.839x`):** Remaining ~110 ms gap is in dense GDN `bf16_rows` output (requires `kDequantGemm` `kOutputOperand` BF16 capability), `SigmoidMul`/`GdnNormGate` BF16 output into `o_proj`/`out_proj`, and `AffineGroupedPipeKernel` (~430 vs ~379 ms).
3. **Depth hard mismatches:** Unchanged from F17/Q35-MLX-PF4 (`1,212` vs TensorFold `1,190` on BF16 truth with zero TensorFold self-variance); remains open.

---

## Verification & Jobs
- `spark`: `q35sp-bld2`..`q35sp-bld6` (`--shared`), `q35sp-base3` (`--gpu`, ticket 3914), `q35sp-diag1` (`--gpu-functional`, ticket 3940), `q35sp-mlx1` (`--gpu`, ticket 3937), `q35sp-mlx2` (`--gpu`, ticket 3948), `q35sp-mlx3` (`--gpu`, ticket 3958; `decode_gpu_test --gtest_filter="*Grouped*"` 4/4 PASS), `q35sp-qual2` (`--gpu-functional`, ticket 3962).
- `spark-b`: `q35sp-bappr1` (`--shared`, ticket 3739; `approvals_test` 6/6 PASS, `approvals_models_test` 2/2 PASS against full store).
- Local: `python3 tools/llmp_boundaries.py` (944 files, 0 problems), `python3 tools/llmp_headers.py` (pass), `git diff --check` (clean).
