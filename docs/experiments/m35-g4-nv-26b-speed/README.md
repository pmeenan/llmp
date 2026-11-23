<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# G4-NV-26B-SPEED: `nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00` prefill/decode optimization, quality re-gate, and 4-slot contamination (M3.5, 2026-11-22)

Slice **G4-NV-26B-SPEED** investigated and closed shared importer, planner, lowering, and CUDA kernel bottlenecks on `nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00be84568a6867111c9a68c9c44fdcffe6` (`G4-NV-26B`, baseline [m35-g4nv26](../m35-g4nv26/README.md)) on `spark` (`~/src/llmp-g4nv26`, `--owner g4nv26`, branched from `484a5c36`).

| Metric | Old native (`e2d73800`) | Wave 1 (`g4nv26-spd1`) | Final Wave 2 (`g4nv26-spd2`) | vLLM v0.33.0 (`g4nv26-speed`) | Final vs old | Final vs vLLM (D-085 `>= 0.909x`) |
| --- | --- | --- | --- | --- | --- | --- |
| 8K prefill (tok/s) | 2,292.3 | 5,459.2 | **5,916.1** | 8,303.4 | **2.581x** | **0.712x** (open gap) |
| 8K decode (tok/s, 128 tok) | 31.50 | 37.22 | **36.86** | 28.66 | **1.170x** | **1.286x PASS** |
| C1 decode (1K prompt, 128 tok) | 32.36 | 38.36 | **38.09** | 29.02 | **1.177x** | **1.313x PASS** |
| C2 decode (1K prompt, 128 tok) | 53.25 | 62.76 | **63.04** | 63.35 | **1.184x** | **0.995x PASS** |
| C4 decode (1K prompt, 128 tok) | 84.60 | 103.69 | **103.88** | 109.60 | **1.228x** | **0.948x PASS** |
| Greedy C1/C2/C4 (`batch`) | C1 true; C2/C4 false | C1 true, C2/C4 false | **all true** | all false | fixed | — |
| Peak `MemAvailable` drop | 37.6–38.4 / 44.2 GiB | 37.5 / 43.0 GiB | **37.5 / 43.0 GiB** | 77.8–78.6 GiB | -1.2 GiB | **~0.50x vLLM** |

**Outcome:**
- **C2 decode (`0.841x -> 0.995x`), C4 decode (`0.772x -> 0.948x`), C1 decode (`1.313x`), and 8K decode (`1.286x`) all PASS D-085 (`>= 0.909x` vLLM)**, with `greedy_ok=true` across C1/C2/C4 and a clean 4-slot contamination pass.
- **8K prefill improved 2.581x (`2,292.3 -> 5,916.1` tok/s, `0.276x -> 0.712x` vLLM)**, closing ~60% of the gap to vLLM. Reaching `>= 0.909x` (`7,548` tok/s) remains an open follow-up; section 5 breaks down the remaining ~300 ms/8K from `nsys` (`g4nv26-prof2`).
- **Pre-registered Q-gate (`n512`, `n8`, `n1`)** and **4-slot `contamination.py`** both **PASS** on the final binary (`g4nv26-qual3`).

## 1. Root causes and shared fixes

1. **Stacked half-atom NVFP4 scale-atom relayout (`src/import/route.{h,cc}`, `src/import/expert_relayout.cc`, `src/import/indexed_parts.cc`):**
   - The existing `G4-NV-26B` artifact already carried `fp4_inputs: true` on all 180 NVFP4 expert arrays, but Gemma 4's `gate`/`up` matrices have `ne = [2816, 704]` where `704 % 128 != 0` (half an MMA scale-atom band), so `expert_relayout.cc` kept them unstacked (`layout: split`), blocking `llmp.moe.experts.cutlass` W4A4 grouped GEMM in prefill and `MoeGemv` in decode.
   - Because `2 * 704 = 1408 = 11 * 128` is a whole multiple of 128 rows, extended `PartRoutePlan::ScaleAtoms(rows, blocks, row_offset, total_rows)` to route 32-row-aligned sub-band runs into a shared stacked `scale_atoms` table (`RelaysOutStackedHalf`, `ne[1] % 64 == 0`), keeping unpaired half-atom tables `split`.
   - Re-importing `/mnt/llm/checkpoints/hf/nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00be84568a6867111c9a68c9c44fdcffe6` (`g4nv26-imp2`) produced artifact `de8e5b24c4e01cc9b8a1c6bc1e9ac443bbeaf66791ce123d5e93762654a19a52` with **120/120 `scale_atoms` + `fp4_inputs: true`** expert arrays (`blk.*.ffn_gate_up_exps` `[2816, 1408]`, `stacked: 2`) and `"stacked": true` in `spec.json`.
2. **`kGeGluTanh` in `llmp.moe.experts.cutlass` and computed 1D F32 `down_scale` (`src/planner/fusions.cc`, `src/kernels/ggml/{capabilities.cc,llmp_ops.{h,cc},lower.cc,llmp_moe.cu}`):**
   - `GatheredAt` in `src/planner/fusions.cc` previously required `down_scale` to be a bare `Weight`, rejecting Gemma 4's computed `b.Mul(w(kExpertScale), w(kDownScale))`; relaxed it to accept any 1D dense F32 vector.
   - Extended `llmp.moe.experts.cutlass` (`AcceptsMoeExperts`, `MoeGluKind`, `GluQuantizeRows`, `GemvSwiglu`) to support `ir::GluKind::kGeGluTanh` under D-130 (`kDeclaredFp4Inputs` + `fp4_inputs` on both `gate_up` and `down`).
3. **Bit-identical BF16 lowering fusions (`src/kernels/ggml/{llmp_ops.h,validate_ext.cc,llmp_fused.cu,recipe_entries.inc,lower.cc}`):**
   - Added `llmp.rms_norm_mul_bf16` (fusing `rms_norm + mul + bf16` when `mul` has no other reader), `llmp.rms_norm_scale_mul_bf16` (collapsing the 4-op router `rms_norm + scale + mul + bf16` into 1 pass), `llmp.geglu_bf16` (vectorized `GeGluBf16Vec4Kernel`), and vectorized `Bf16Vec4Kernel` in `RunBf16`, adding `+8.4%` (`5,459 -> 5,916` tok/s) on 8K prefill.

**Abandoned experiments (reverted per AGENTS.md rule 11):**
- `K512` in `fa2_prefill_kernels.cu` (`g4nv26-spd3`): regressed 8K prefill to `2,604` tok/s due to local-memory register spilling (16 rows/warp × 512 dims = 256 F32 accumulators > 255 regs/thread).
- `TryHeuristicBf16Gemm` in `mul_mat_cublas.cu` (`g4nv26-spd4`): measured `0.999x` (`5,913` vs `5,916` tok/s; cuBLASLt still selects `cutlass_80` for F32-out `q_proj`/`o_proj`).

## 2. Provenance, build, and unit tests (`spark`)

- **Host:** `spark` (`~/src/llmp-g4nv26`, `--owner g4nv26`)
- **Checkpoint:** `nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00be84568a6867111c9a68c9c44fdcffe6`
- **Artifact:** `de8e5b24c4e01cc9b8a1c6bc1e9ac443bbeaf66791ce123d5e93762654a19a52` (`~/.local/share/llmp/m35-g4nv26/store-stacked`, imported in `g4nv26-imp2`, `--shared`, rc 0)
- **Build & speed timeline (`spark-native`):**
  - `g4nv26-spd2` (section 4) ran on the Wave 2 `g4nv26-bld8` build prior to the reverted `g4nv26-spd3` / `g4nv26-spd4` experiments.
  - After reverting those experiments, `g4nv26-bld14` ninja rebuilt the targets cleanly and `g4nv26-ut1` / `g4nv26-qual3` verified the rebuilt binaries:
    - `llmp`: `7f11edde9d5e4b24e36ef7276774f90e15471d3520b9dc796a0fceecc2a21ec7`
    - `llmp-runtime`: `9e548031c1dbeaf88877538f9e521045990249d6e7d46b799ac7d20378b69323`
- **Unit tests (`g4nv26-ut1`, `--shared`, rc 0):** SDK `ctest --test-dir build/spark-native --output-on-failure --no-tests=error -R '(ImportRouteTest|ImportExpertRelayoutTest|PlannerPatternCoverageTest|GgmlLowerQwen38)'` — **128/128 passed (0 skipped)**, including new tests:
  - `ImportRouteTest.ScaleAtomsStackedHalfBandsCoverWholeSpanLosslessly`
  - `ImportExpertRelayoutTest.StackedHalfAtomGateUpDecodesToSplitSources`
  - `PlannerPatternCoverageTest.MoeExpertsTakeComputedDownScaleAndGeGlu`
  - `GgmlLowerQwen38` `kGeGluTanh` D-130 checks and updated frozen placement hashes (`llmp.rms_norm_mul_bf16`).
- **Static checks (workstation):** `python3 tools/llmp_headers.py` (0 errors), `python3 tools/llmp_boundaries.py` (924 files, 0 problems), `git diff --check` (clean).

## 3. Pre-registered quality gate and 4-slot contamination (`g4nv26-qual3`; `--gpu-functional --mem 48G`, rc 0)

Evaluated against the unchanged `G4-NV-26B` pre-registered bounds ([bounds-nvfp4-truthspread-turn-text.json](../m35-g4nv26/bounds-nvfp4-truthspread-turn-text.json): `max_mean_abs_nll_diff = 0.328`, `max_hard_mismatches = 286`, `max_abs_ppl_delta_pct = 1.9301%`, 5,115 turn rows) and BF16 `sdpa` truth (`PPL 43.7915`) + vLLM v0.33.0 (`b2560`, `b3072`, `b4096`):

- **Greedy smoke:** `"The capital of France is Paris."` (`temperature=0`, `context=4096`).

| Native chunk (sha256) | vs BF16 `sdpa` truth (mean \|dNLL\| / hard / PPL) | vs `vllm-b2560` | vs `vllm-b3072` | vs `vllm-b4096` | Verdict |
| --- | --- | --- | --- | --- | --- |
| `n512` (`234d30b0…`) | **0.2729 / 187 / +0.3332%** (PPL 43.9374) | 0.2768 / 200 / +0.162% | 0.2813 / 202 / -0.506% | 0.2795 / 219 / -0.710% | **PASS** |
| `n8` (`5038fc90…`) | **0.2184 / 120 / +0.9482%** (PPL 44.2067) | 0.2568 / 196 / +0.776% | 0.2632 / 184 / +0.104% | 0.2570 / 191 / -0.101% | **PASS** |
| `n1` (`c70ccc5d…`) | **0.2188 / 116 / +1.4699%** (PPL 44.4352) | 0.2523 / 182 / +1.297% | 0.2592 / 196 / +0.621% | 0.2569 / 193 / +0.415% | **PASS** |

- **4-slot contamination (`contamination.py`, `--slots 4 --context 16384 --chunk 0`, `ids.i32`):**
  - Order invariance: **4/4 `identical: true`**
  - Same-prompt batching: **`same_prompt_identical: true`** (`[true, true, true, true]`)
  - Teacher-forced solo vs batched: **4/4 `identical: true`**, `mean_abs_nll_diff = 0.0`, `max_abs_nll_diff = 0.0`.

## 4. Speed (`g4nv26-spd2`; `--gpu` exclusive, `spark`, 2 native arms with page cache dropped)

IDs: `ids.i32` (`998150fd75d8f0ebe097865b68fee08e5855816198306e43498fd432717edf89`). Production defaults, F16 K/V, context `16,384`. Compared against the `G4-NV-26B` vLLM v0.33.0 baseline (`g4nv26-speed`).

| Cell | Native arm a / b (mean) | vLLM v0.33.0 median | Ratio (native / vLLM) | D-085 (`>= 0.909x`) |
| --- | --- | --- | --- | --- |
| 8K prefill (tok/s) | 5,889.4 / 5,942.8 (**5,916.1**) | 8,303.4 | **0.712x** (-28.8%) | **FAIL (open)** |
| 8K decode (tok/s, 128 tok) | 36.94 / 36.78 (**36.86**) | 28.66 | **1.286x** (+28.6%) | **PASS** |
| C1 decode (1K prompt, 128 tok) | 38.16 / 38.02 (**38.09**) | 29.02 | **1.313x** (+31.3%) | **PASS** |
| C2 decode (1K prompt, 128 tok) | 63.23 / 62.86 (**63.04**) | 63.35 | **0.995x** (-0.5%) | **PASS** |
| C4 decode (1K prompt, 128 tok) | 104.55 / 103.20 (**103.88**) | 109.60 | **0.948x** (-5.2%) | **PASS** |

## 5. Remaining 8K prefill gap (`g4nv26-prof2`, `nsys` kernel summary)

Closing the remaining ~300 ms/8K to reach `>= 7,548` tok/s (`0.909x` vLLM) points to three shared bottlenecks in `g4nv26-prof2`:

1. **D=512 global attention (`flash_attn_ext_f16<512, 512, 8, 8>`, `11.8%` = ~163 ms/8K across 5 global layers):** needs a warp-split-D FA2/FA3 prefill kernel (16 rows/warp × 512 dims exceeds the 255-register hardware limit in the current single-warp layout).
2. **Dense BF16 linear F32-out GEMMs (`cutlass_80_tensorop_s16816gemm_bf16`, `12.5%` = ~173 ms/8K) + F32 residual/post-norms (`rms_norm_f32`, `10.4%` = ~144 ms/8K):** needs D-126 BF16 intermediate carry across `attention.dense` and `ffn.moe` so `q_proj`/`o_proj` run in BF16-out TMA (`nvjet_sm121`) kernels.
3. **Sliding-window 4-segment `concat_cont` (`4.5%` = ~62 ms/8K):** `JoinSegmentOutputs` in `attention_core.cc` left-associates 3 binary `b.Concat`s over 4 × 1,024-row segments (`9,216` rows copied instead of `4,096`).
