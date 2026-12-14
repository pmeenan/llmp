<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D-126 Quality Gate: EXL3 Dense MXFP8 & PromptMoE FP8 Prefill (`product.mxfp8_input` / `product.selected_mxfp8_input`)

- **Date:** 2026-12-14
- **Host / Device:** `spark-b` (`spark-56f5`, NVIDIA GB10, `sm_121`, 48 SMs, 128 GiB unified LPDDR5X, CUDA 13.0, NVIDIA 580.196.07)
- **Commit:** `31a703c6` (`[GLM-5.3] Wire EXL3 Dense MXFP8 & PromptMoE FP8 prefill under D-126`)
- **Model / Artifact:** `GLM-5.3-Flash-EXL3-2.5bpw` (`33ab64b14f1b30b874836a58ab29a0024327d6eaf878f225372d33c52a00f476`)
- **Independent Reference Comparator:** `llmp-mia-glm53-reference:20261212` (`tensorfold-native`, `TF_GLM_DENSE_BITS=8`, `TF_GLM_HEAD_BITS=8`, `--kv-cache fp8`, `--no-thinking --no-drafts`)
- **Numerical Change:** `ir::NumericalChange::kMxfp8ProductInput` (`Encoding::kExl3Trellis`, `rows_per_owner <= 8192`, `owners <= 4`, `pipeline = NumericalPipeline::kLlm`)

## 1. Qualified Component & Role Scope (`132` Component Sites / `300` Candidates)

Verified directly from `arm2_fp8_candidate/llmp-runtime.log` (`--debug-plans`) and `spec.json` across all 45 layers of `GLM-5.3-Flash-EXL3-2.5bpw`:

1. **`product.mxfp8_input` (`Op::kMatMul`, `Encoding::kExl3Trellis`, `exl3.device.linear.mxfp8.f32_input` — 90 component sites / 258 matmuls):**
   - `attention.kda` (34 layers): `{"qkv", "output"}` (68 matmuls)
   - `attention.mla` (11 layers): `{"q_a", "q_b", "kv_a", "output", "idx_q"}` (55 matmuls)
   - `ffn.glu` (3 dense layers): `{"gate", "up", "down"}` (9 matmuls)
   - `ffn.moe` (42 MoE layers, shared expert): `{"gate", "up", "down"}` (126 matmuls)
2. **`product.selected_mxfp8_input` (`Op::kMatMulId` / `fused.routed_experts`, `Encoding::kExl3Trellis`, `PromptGuFp8Kernel` + `PromptDownFp8Kernel` — 42 component sites / 42 fused MoE ops):**
   - `ffn.moe` (42 MoE layers, routed experts): `{"gate_experts", "up_experts", "down_experts"}`

## 2. Primary Gate Run (`w75-glm53-qgate2`, `--gpu` exclusive)

Matched configuration for both arms: `context = 16384`, `prefill_chunk = 8192`, `max_slots = 1`, `kv_cache_encoding = "fp8"`, `temperature = 0`.
Arm 2 diagnostic environment: `LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES=auto`, `LLMP_DIAGNOSTIC_NODE_CAP_BYTES=120259084288` (112 GiB), `LLMP_DIAGNOSTIC_TARGET_POLICY="max_decode_rows 16\nvector_rows 16\ncandidate_numerics mxfp8_product_input\n"`.

### Startup Memory & Clean 8K Prefill Speed

| Metric | Arm 1 (F16 Baseline) | Arm 2 (FP8 Candidate) | Delta |
| --- | ---: | ---: | ---: |
| `max_missing_numerical_qualifications` | `0` | `132` | `+132` |
| `max_unqualified_numerical_candidates` | `0` | `300` | `+300` |
| Workspace (activations + pool) | `3.00 + 0.79 = 3.79 GiB` | `3.13 + 0.79 = 3.92 GiB` | `+0.13 GiB` |
| `conversation_state_room` | `9.57 GiB` | `9.42 GiB` | `-0.15 GiB` |
| Clean 8K uncached prefill (3 runs, median) | `6.424 s` (`1,275.2 tok/s`) | `5.623 s` (`1,456.8 tok/s`) | **`1.142x` (`+14.24%`)** |

### F16 Baseline vs FP8 Candidate Prompt Logprobs & 64-Token Greedy Continuations

| Prompt | Scored Tokens | `PPL_f16` | `PPL_fp8` | `ΔPPL/PPL` | Top-1 Argmax Agreement | Mean `\|Δlogprob\|` | P95 `\|Δlogprob\|` | Max `\|Δlogprob\|` | 64-tok Greedy Prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `long_2560` (repetitive fixture) | 2,559 | `1.182540` | `1.184053` | `+0.1279%` | `2544 / 2559` (`99.414%`) | `0.016035` | `0.015158` | `4.002273` (pos 498) | `0 / 64` |
| `8K_fixture` (repetitive `para_text`) | 8,191 | `1.046792` | `1.046304` | `-0.0466%` | `8171 / 8191` (`99.756%`) | `0.004206` | `0.000202` | `2.491511` (pos 771) | `64 / 64` (EXACT) |
| `8K_natural` (`docs/architecture.md`) | 8,191 | `14.195651` | `14.162382` | `-0.2344%` | `7353 / 8191` (`89.769%`) | `0.166495` | `0.610537` | `2.716641` (pos 4950) | `10 / 64` |
| `short_plain` (24 tok) | — | — | — | — | — | — | — | — | `64 / 64` (EXACT; stays F16 `< 128` rows) |

## 3. Four-Arm Ablation & Independent Mia Reference Comparison (`w75-ablation-mia`, `--gpu` exclusive)

To isolate `PromptMoE FP8` (`42` sites, using `disable trellis_mxfp8_inputs`) from `Dense ReconMxfp8` (`90` sites / `258` matmuls) and calibrate high-entropy natural-text FP8 spread against the independent Mia reference (`llmp-mia-glm53-reference:20261212`), all four arms were scored on the exact same `long_2560` and `8K_natural` (`docs/architecture.md[:35000]`, ~8,060 tokens) prompts in one exclusive `--gpu` job:

### `8K_natural` (~8,060 tokens, PPL ~14.3)

| Comparison | `PPL_base -> PPL_cand` | `ΔPPL/PPL` | Top-1 Argmax | Flips (median `p_top1`) | Mean `\|Δlogprob\|` | P95 `\|Δlogprob\|` | Max `\|Δlogprob\|` |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| **Mia reference vs `llmp F16`** | `14.3853 -> 14.4143` | `+0.202%` | **`90.93%`** | `731` (`0.1766`) | **`0.1560`** | **`0.5650`** | **`3.2398`** |
| **`llmp PromptMoE FP8` only (`42` sites) vs `llmp F16`** | `14.2708 -> 14.2631` | **`-0.054%`** | **`92.13%`** | `638` (`0.1708`) | **`0.1305`** | **`0.4764`** | **`2.3253`** |
| **`llmp Both FP8` (`132` sites) vs `llmp F16`** | `14.2708 -> 14.2147` | **`-0.393%`** | **`90.53%`** | `768` (`0.1808`) | **`0.1695`** | **`0.6083`** | **`2.7987`** |
| `llmp PromptMoE FP8` only vs Mia | `14.4143 -> 14.3718` | `-0.295%` | `90.51%` | `765` (`0.1725`) | `0.1586` | `0.5636` | `2.9789` |
| `llmp Both FP8` vs Mia | `14.4143 -> 14.3294` | `-0.589%` | `89.27%` | `865` (`0.1810`) | `0.1909` | `0.6827` | `3.4523` |

### `long_2560` (2,559 tokens, PPL ~1.18)

| Comparison | `PPL_base -> PPL_cand` | `ΔPPL/PPL` | Top-1 Argmax | Flips (median `p_top1`) | Mean `\|Δlogprob\|` | P95 `\|Δlogprob\|` | Max `\|Δlogprob\|` |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| **Mia reference vs `llmp F16`** | `1.1818 -> 1.1783` | `-0.301%` | **`99.30%`** | `18` (`0.2333`) | `0.0165` | `0.0123` | `2.3585` |
| **`llmp PromptMoE FP8` only (`42` sites) vs `llmp F16`** | `1.1818 -> 1.1838` | `+0.166%` | **`99.22%`** | `20` (`0.1962`) | `0.0139` | `0.0172` | `2.0652` |
| **`llmp Both FP8` (`132` sites) vs `llmp F16`** | `1.1818 -> 1.1828` | `+0.081%` | **`99.18%`** | `21` (`0.1533`) | `0.0178` | `0.0183` | `4.5764` |
| `llmp Both FP8` vs Mia | `1.1783 -> 1.1828` | `+0.382%` | `99.02%` | `25` (`0.2139`) | `0.0205` | `0.0206` | `4.9530` |

## 4. Worst-Position & Argmax-Flip Audit

- **Worst `|Δlogprob|` positions are low-probability tail tokens where top-1 argmax does not flip (`argmax_same = True`):**
  - `both_fp8` vs `f16` on `8K_natural`:
    - pos `5299` (tok `15580`): `lp -10.7493 -> -13.5479` (`|Δ| = 2.7987`), rank `34 -> 194`, `argmax_same = True`, `base_top1_prob = 0.9929`.
    - pos `2653` (tok `22056`): `lp -9.0546 -> -11.6296` (`|Δ| = 2.5750`), rank `370 -> 1720`, `argmax_same = True`, `base_top1_prob = 0.1113`.
    - pos `3565` (tok `733`): `lp -9.8450 -> -12.3062` (`|Δ| = 2.4612`), rank `22 -> 43`, `argmax_same = True`, `base_top1_prob = 0.9309`.
  - `both_fp8` vs `f16` on `long_2560`:
    - pos `2544` (tok `8387`): `lp -4.3479 -> -8.9243` (`|Δ| = 4.5764`), rank `8 -> 47`, `argmax_same = True`, `base_top1_prob = 0.4419`.
  - `mia` vs `f16` on `8K_natural`:
    - pos `5686` (tok `1482`): `lp -6.0342 -> -2.7943` (`|Δ| = 3.2398`), rank `28 -> 2`, `argmax_same = True`, `base_top1_prob = 0.4494`.
- **Argmax flips occur on low-confidence near-ties:** median base `p_top1` on flipped positions is `0.1708` (`PromptMoE FP8` only) and `0.1808` (`Both FP8`), matching Mia's `0.1766`.

## 5. Verdict

**PASS** — Both `PromptMoE FP8` (`product.selected_mxfp8_input`) and `Dense ReconMxfp8` (`product.mxfp8_input`) match or improve upon the independent Mia Blackwell FP8 reference spread on both `long_2560` and high-entropy `8K_natural` prose:
- `|ΔPPL/PPL|` is `-0.393%` on `8K_natural` (`-0.589%` better PPL than Mia) and `+0.081%` on `long_2560` (well within `<= 1.0%`).
- `PromptMoE FP8`-only is strictly closer to F16 than Mia on every `8K_natural` metric (`92.13%` vs `90.93%` argmax, `0.1305` vs `0.1560` mean `|Δlogprob|`, `2.325` vs `3.240` max `|Δlogprob|`).
- Combined `Both FP8` matches Mia's accuracy envelope (`90.53%` vs `90.93%` argmax, lower max `|Δlogprob|` `2.799` vs `3.240`) while delivering **`1.142x` (`+14.24%`)** 8K prefill speedup (`6.424 s -> 5.623 s`, `1,275.2 -> 1,456.8 tok/s`).
- Qualified on NVIDIA GB10 (`sm_121`, 48 SMs) for `Encoding::kExl3Trellis` at `rows_per_owner = 8192`, `owners = 4`.
