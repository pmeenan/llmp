<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2 D=256 GQA=2 F32-Q Unification & Gemma 4 NVFP4 D-142 Qualification

Date: 2026-11-25  
Host: `spark-b` (`spark-56f5`), GB10 (`sm_121`)  
Candidate: `llmp-runtime` (workstation `cross` build on top of `4ef6e7b8`, binary sha256 `7d593e72ac3d89dc93be69825a298a0d2329921d1761782b553ec0519406f9e7`)  
Reference: `vLLM v0.33.0` (`llmp-vllm-reference:20261103`, `--dtype bfloat16 --kv-cache-dtype bfloat16 --max-num-seqs 4 --no-enable-prefix-caching --generation-config vllm --limit-mm-per-prompt '{"image":0,"video":0}' --max-num-batched-tokens 8192`)

## Root Cause & Shared-Path Fix (D-107)

`track1-g4-nvfp4-qual2` (`4ef6e7b8`) exposed a C1 vs C2/C4 attention precision and reduction mismatch on `D=256, GQA=2` single-row decode:
- `b20c42b8` routed `C1` `D=256, GQA=2` to `ggml.flash_attn_ext.mma_gqa2` (F16-Q), while `ab996875` routed `OwnerAttention` with `(kv_heads * n) >= 32` to `OwnerD256SplitKGroup` (F32-Q Split-K FlashDecoding).
- Even after restoring `C1` to `vec_d256` (F32-Q) and lowering `OwnerD256SplitKGroup` to `(kv_heads * n) >= 16`, a `--gpu-functional` greedy probe (`track2-d256-f32q-greedy4`, `spark-b`) showed that `vec_d256` (`fattn-vec.cuh`) vs `OwnerD256SplitKGroup` (`exp2f`, 4-token batched softmax, owner-dependent `GroupSplitKCount`) still differed by 1–2 ULPs and triggered greedy flips on `26B C2` and `31B C2/C4`.

**Unified shared-path solution (zero per-model branches):**
1. **`src/kernels/ggml/lower.cc`:** Restored `C1` `D=256, GQA=2` decode to prefer `kFlashAttnVec256Name` when `device_.flash_attn_vec256(node)` holds.
2. **`src/kernels/ggml/capabilities.cc`:** Lowered the `OwnerD256SplitKGroup` routing threshold in `AcceptsOwnerAttention` from `(kv_heads * n) >= 32` to `(kv_heads * n) >= 16` so `C2` and `C4` on both `kv=8` (26B) and `kv=16` (31B) route to `OwnerD256SplitKGroup`.
3. **`src/kernels/ggml/fattn_owner_common.h`, `src/kernels/ggml/fattn_owner_common.cu`, `src/kernels/ggml/fattn.cu`:**
   - Made `GroupSplitKCount` owner-invariant for `D=256, Group=2, owners <= 4` (`owners_eff = 2`, giving `splits = 12` for `kv=8` and `splits = 6` for `kv=16`, zero wave tail across `C1..C4` on GB10's 48 SMs).
   - Dispatched single-owner `D=256, GQA=2` F16 K/V decode in `PlanFlashAttnVec256` / `FlashAttnVec256` to the exact same `QueueGroupSplitK<256, 2, Softcap, false>` kernel (`SupportsSingleD256Gqa2SplitK` / `PlanFlashAttnSingleD256Gqa2SplitK` / `FlashAttnSingleD256Gqa2SplitK`).

## Functional Greedy Parity Verification (`track2-d256-f32q-greedy5`)

- **Job:** `spark-b` `--gpu-functional --mem 65G` `track2-d256-f32q-greedy5` (`rc 0`, ticket 4356, log `/home/pmeenan/.local/share/llmp/jobs/track2-d256-f32q-greedy5/log`)
- **Result:** **`ALL_GREEDY_OK=True`** — **`all_exact=True` (zero flips, zero near-ties)** across every cell (`C1`, `C2`, `C4`) on BOTH `gemma-4-26b-a4b-nvfp4` and `gemma-4-31b-it-nvfp4`.

## Protocol & Controls (D-142)

- **Runner:** `tools/fast_abba.py` (`--repeats 1 --gen 128 --gen-long 256 --fail-fast 0.96 --slots 4 --cells 1,2,4 --prompt 1024 --depths 8192 --context 16384`).
- **Jobs on `spark-b` (`--gpu` exclusive, page cache dropped before start and before each `swap` arm):**
  - `track2-d256-f32q-qual2` (ticket 4360, `--timeout 5400`, log `/home/pmeenan/.local/share/llmp/jobs/track2-d256-f32q-qual2/log`): completed `gemma-4-26b-a4b-nvfp4` (`--mode dual --vllm-gpu-util 0.40 --blocks 5`, `rc 0`, `QUALIFIED`), then hit the 5400s wall-clock limit during Block 3 of `gemma-4-31b-it-nvfp4`.
  - `track2-d256-f32q-31b-qual` (ticket 4362, `--timeout 6600`, log `/home/pmeenan/.local/share/llmp/jobs/track2-d256-f32q-31b-qual/log`): dedicated run for `gemma-4-31b-it-nvfp4` (`--mode swap --vllm-gpu-util 0.65 --blocks 3`, completed 3/3 blocks).
- **Gate evaluation:** `tools/parity_gate.py`.

## Summary Verdict

| Model | Job ID (Host) | Blocks | `greedy_ok` | `cache_n_violations` | Cells `faster` | `slower` | Blocking / Non-`faster` Cells | D-142 Verdict | `approvals.cc` Status |
| --- | --- | ---: | --- | ---: | --- | ---: | --- | --- | --- |
| `gemma-4-26b-a4b-nvfp4` | `track2-d256-f32q-qual2` (`spark-b`) | 5/5 | **`true`** | 0 | **5/5 required** (7/8 total) | 0 | none (`c4_wall_tok_s` `1.0018×` `unresolved`, non-blocking) | **`QUALIFIED`** | `kQualified` |
| `gemma-4-31b-it-nvfp4` | `track2-d256-f32q-31b-qual` (`spark-b`) | 3/3 | **`true`** | 0 | 3/5 required (5/8 total) | 0 | `decode_8k` (`1.0199× [0.9983, 1.0419]`), `c4_decode` (`1.0004× [0.9903, 1.0106]`) | **`NOT_QUALIFIED`** | `kUnresolved` |

---

## 1. `gemma-4-26b-a4b-nvfp4` (`track2-d256-f32q-qual2`, `spark-b`)

- **Artifact:** `de8e5b24c4e01cc9b8a1c6bc1e9ac443bbeaf66791ce123d5e93762654a19a52` (`17.53 GiB`)
- **Checkpoint:** `/mnt/llm/checkpoints/hf/nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00be84568a6867111c9a68c9c44fdcffe6`
- **Controls:** `mode=dual` (`--vllm-gpu-util 0.40`), `blocks=5/5`, `greedy_ok=true`, `cache_n_violations=0`.

| Cell | Phase | `llmp` mean ± std (tok/s) | `vLLM v0.33.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 7470.89 ± 31.90 | 6643.04 ± 16.99 | **1.1246×** | [1.1210, 1.1283] | 0.0071 | `faster` |
| `decode_8k` | decode | 36.11 ± 0.07 | 28.84 ± 0.05 | **1.2523×** | [1.2515, 1.2532] | 0.0018 | `faster` |
| `c1_decode` | decode | 37.34 ± 0.09 | 29.42 ± 0.01 | **1.2695×** | [1.2662, 1.2728] | 0.0068 | `faster` |
| `c2_decode` | decode | 65.35 ± 1.31 | 61.81 ± 0.38 | **1.0570×** | [1.0349, 1.0796] | 0.0468 | `faster` |
| `c4_decode` | decode | 104.93 ± 0.19 | 104.43 ± 0.50 | **1.0048×** | [1.0015, 1.0082] | 0.0068 | `faster` |
| `c1_wall_tok_s` | wall | 35.74 ± 0.05 | 28.55 ± 0.01 | **1.2517×** | [1.2506, 1.2529] | 0.0022 | `faster` |
| `c2_wall_tok_s` | wall | 60.72 ± 0.16 | 58.24 ± 0.19 | **1.0425×** | [1.0398, 1.0452] | 0.0053 | `faster` |
| `c4_wall_tok_s` | wall | 95.04 ± 0.27 | 94.87 ± 0.45 | **1.0018×** | [0.9976, 1.0061] | 0.0090 | `unresolved` |

`parity_gate.py` verdict: **`QUALIFIED`** (all 5 required speed cells `faster` with 95% CI strictly above `1.000×`, `greedy_ok=true`, 0 `slower` wall cells).

---

## 2. `gemma-4-31b-it-nvfp4` (`track2-d256-f32q-31b-qual`, `spark-b`)

- **Artifact:** `52782f78a71087ca890676fe015c8beff5c11c2ee071279c4f08c7af058e6a47` (`30.42 GiB`)
- **Checkpoint:** `/mnt/llm/checkpoints/hf/nvidia/Gemma-4-31B-IT-NVFP4@4135a98a9b728a548947683219633b25682223ac`
- **Controls:** `mode=swap` (`--vllm-gpu-util 0.65`), `blocks=3/3`, `greedy_ok=true`, `cache_n_violations=0`.

| Cell | Phase | `llmp` mean ± std (tok/s) | `vLLM v0.33.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 1789.71 ± 10.08 | 1409.26 ± 4.15 | **1.2700×** | [1.2609, 1.2791] | 0.0066 | `faster` |
| `decode_8k` | decode | 6.70 ± 0.09 | 6.57 ± 0.01 | **1.0199×** | [0.9983, 1.0419] | 0.0165 | `unresolved` |
| `c1_decode` | decode | 6.91 ± 0.01 | 6.68 ± 0.01 | **1.0342×** | [1.0324, 1.0361] | 0.0015 | `faster` |
| `c2_decode` | decode | 13.98 ± 0.06 | 12.36 ± 0.64 | **1.1319×** | [1.0556, 1.2136] | 0.0585 | `faster` |
| `c4_decode` | decode | 24.97 ± 0.13 | 24.96 ± 0.03 | **1.0004×** | [0.9903, 1.0106] | 0.0080 | `unresolved` |
| `c1_wall_tok_s` | wall | 6.75 ± 0.01 | 6.55 ± 0.01 | **1.0314×** | [1.0300, 1.0329] | 0.0012 | `faster` |
| `c2_wall_tok_s` | wall | 12.74 ± 0.06 | 11.85 ± 0.58 | **1.0760×** | [1.0043, 1.1528] | 0.0552 | `faster` |
| `c4_wall_tok_s` | wall | 22.66 ± 0.14 | 22.82 ± 0.03 | **0.9928×** | [0.9815, 1.0042] | 0.0084 | `unresolved` |

`parity_gate.py` verdict: **`NOT_QUALIFIED`** (`greedy_ok=true` resolved on all cells; 0 `slower` cells; `decode_8k` `1.0199× [0.9983, 1.0419]` and `c4_decode` `1.0004× [0.9903, 1.0106]` remain `unresolved` with 95% CIs spanning `1.000×`; `approvals.cc` stays `kUnresolved`).
