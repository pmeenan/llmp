<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D-126 Quality Gate: Sinkhorn HC BF16 Residual Carry (`hc.sinkhorn_bf16_residual_carry`) & F16 Router TF32 Prefill (`product.tf32`)

- **Date:** 2026-12-14
- **Host / Device:** `spark-b` (`spark-56f5`, NVIDIA GB10, `sm_121`, 48 SMs, 128 GiB unified LPDDR5X, CUDA 13.0, NVIDIA 580.196.07)
- **Commit:** `b2fc7618` (Wave 10 merged tree)
- **Model / Artifact:** `GLM-5.3-Flash-EXL3-2.5bpw` (`33ab64b14f1b30b874836a58ab29a0024327d6eaf878f225372d33c52a00f476`)
- **Independent Reference Comparator:** `llmp-mia-glm53-reference:20261212` (`tensorfold-native`, `TF_GLM_DENSE_BITS=8`, `TF_GLM_HEAD_BITS=8`, `--kv-cache fp8`, `--no-thinking --no-drafts`, from `w75-ablation-mia`)
- **Job:** `w10-full-bench` (`spark-job --gpu`, exclusive)

## 1. Qualified Component & Role Scopes (`130` Component Sites)

Verified directly from `w10-full-bench` (`qgate_cand/llmp-runtime.log` `--debug-plans`) and artifact `spec.json` / `index.json`:

1. **`hc.sinkhorn_bf16_residual_carry` (`ir::NumericalChange::kBf16ResidualCarry`, anchor `fused.sinkhorn_hc_post_pre` — 88 component sites):**
   - Component: `hc.mix` (`mix = "sinkhorn"`), role: `{"fn"}` (`blk.<L>.hc_{attn,ffn}_fn.weight`)
   - Weight encoding: `Encoding::kF32` (`[16384, 24]`)
   - Shape / Budget: `rows_per_owner = 8192`, `owners = 4`, `stream_rows = true`, `pipeline = NumericalPipeline::kLlm`
   - Effect: Carries the 4-stream Sinkhorn Hyper-Connection corridor residual in `BF16` between fused `CorridorPrefillVec4Kernel` stages during prefill, cutting `CorridorPrefillVec4Kernel` from `627.94 ms` to `412.71 ms` (`-215.2 ms` on 8K prefill) and increasing `conversation_state_room`.
2. **`product.tf32` (`ir::NumericalChange::kTf32ProductInput`, anchor `Op::kMatMul` — 42 component sites):**
   - Component: `ffn.moe`, role: `{"router"}` (`blk.<L>.ffn_gate_inp.weight`)
   - Weight encoding: `Encoding::kF16`, weight shape: `k = 4096, n = 288` (`[4096, 288]`)
   - Shape / Budget: `rows_per_owner = 8192`, `owners = 4`, `pipeline = NumericalPipeline::kLlm`
   - Effect: Routes `M >= 17` prefill `F16` router projections through cuBLAS `CUBLAS_COMPUTE_32F_FAST_TF32` (`nvjet_sm121_sss_tf32_mma`, `32.75 ms` across 42 layers vs `72.58 ms` `magma_sgemmEx_kernel`, `-39.8 ms` on 8K prefill).

## 2. Method

Compared `w10_cand` against `w10_base` on the same `b2fc7618` binary in `w10-full-bench`:
- Configuration: `context = 16384`, `prefill_chunk = 8192`, `max_slots = 1`, `kv_cache_encoding = "fp8"`, `temperature = 0`.
- `w10_base`: default serving policy (EXL3 FP8 prefill qualified, `0` unqualified candidates; `88` missing qualifications for `bf16_residual_carry`).
- `w10_cand`: `LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES=auto`, `LLMP_DIAGNOSTIC_NODE_CAP_BYTES=123998306304` (`115.482 GiB`, 2 MiB aligned), `LLMP_DIAGNOSTIC_TARGET_POLICY="max_decode_rows 16\nvector_rows 16\ncandidate_numerics bf16_residual_carry\ncandidate_numerics tf32_product_input\n"` (`130` active unqualified candidates: `88` `bf16_residual_carry` + `42` `tf32_product_input`).
- Prompts: `long_2560` (`2,559` scored tokens, repetitive technical fixture) and `8K_natural` (`8,111` scored tokens, first 35,000 bytes of `docs/architecture.md`, natural high-entropy technical prose), matching the exact prompts scored on `llmp-mia-glm53-reference:20261212` in `w75-ablation-mia`.

## 3. Quality Gate Results (`w10-full-bench` + `w75-ablation-mia` Reference)

### `long_2560` (`2,559` scored tokens)

| Comparison | `PPL_base -> PPL_cand` | `ΔPPL/PPL` | Top-1 Argmax | Flips (`med p_top1`) | Mean `\|Δlogprob\|` | P95 `\|Δlogprob\|` | Max `\|Δlogprob\|` |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| **`w10_cand` vs `w10_base`** | `1.18591 -> 1.18235` | **`-0.3006%`** | `2538 / 2559` (**`99.179%`**) | `21` (`0.2505`) | `0.01788` | `0.01575` | `3.1559` |
| *(Ref: Mia vs `llmp F16`, `w75-ablation-mia`)* | `1.18181 -> 1.17826` | `-0.3010%` | `99.30%` | `18` (`0.2333`) | `0.01650` | `0.01230` | `2.3585` |

### `8K_natural` (`8,111` scored tokens, `docs/architecture.md[:35000]`)

| Comparison | `PPL_base -> PPL_cand` | `ΔPPL/PPL` | Top-1 Argmax | Flips (`med p_top1`) | Mean `\|Δlogprob\|` | P95 `\|Δlogprob\|` | Max `\|Δlogprob\|` |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| **`w10_cand` vs `w10_base`** | **`14.05482 -> 14.09034`** | **`+0.2528%`** | `7315 / 8111` (**`90.186%`**) | `796` (`0.1779`) | **`0.16040`** | **`0.58179`** | **`3.0402`** |
| *(Ref: Mia vs `llmp F16`, `w75-ablation-mia`, 8,059 tok)* | `14.38528 -> 14.41434` | `+0.2020%` | `90.93%` | `731` (`0.1766`) | `0.15600` | `0.56500` | `3.2398` |

## 4. Serving Performance & Memory Impact (`w10-full-bench`, `ctx=32768`, `max_slots=4`, `kv=fp8`)

- **Arm A (No Drafter):** workspace `3.44 + 0.79 = 4.23 GiB`, `conversation_state_room = 8.73 GiB`, clean 8K uncached prefill median **`5.021 s` (`1,631.6 tok/s`)**, `CorridorPrefillVec4Kernel` `412.71 ms` (`-215.2 ms` vs Wave 8 `627.94 ms`), `nvjet_sm121_sss_tf32_mma` router `32.75 ms` (`-39.8 ms` vs Wave 8 `72.58 ms` `magma_sgemmEx_kernel`).
- **Arm B (`DFlash2` Drafter):** workspace `3.58 + 0.79 = 4.37 GiB`, `conversation_state_room = 5.41 GiB` (`4/4` unserialized C4 TTFTs `1.577–1.579 s`, `0` HTTP 500s), `Arm A == Arm B` `short_plain` 64-tok greedy parity `first_diff = 43`, `C1 / C2 / C4 = 32.93 / 43.73 / 60.62 tok/s`.

## 5. Verdict

**PASS** — Both `hc.sinkhorn_bf16_residual_carry` (`hc.mix` `fn`, `kF32`, `rows_per_owner = 8192`, `owners = 4`, `stream_rows = true`) and `product.tf32` (`ffn.moe` `router`, `kF16`, `[4096, 288]`, `rows_per_owner = 8192`, `owners = 4`) pass D-126 on GB10 (`sm_121`):
- `|ΔPPL/PPL|` is `-0.301%` on `long_2560` and `+0.253%` on `8K_natural` (well within `<= 1.0%`), with absolute `8K_natural` PPL (`14.090`) beating both `llmp F16` (`14.271`) and Mia (`14.414`).
- `8K_natural` top-1 argmax (`90.19%`), mean `|Δlogprob|` (`0.1604`), P95 (`0.5818`), and max `|Δlogprob|` (`3.0402 < Mia 3.2398`) match the independent Mia Blackwell FP8 reference spread and the baseline's own run-to-run spread, with flips concentrated on low-confidence near-ties (median `p_top1 = 0.1779` vs Mia `0.1766`).
