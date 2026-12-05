<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Wave 37C: GGUF INT8 MMA MoE `BF16` Down Output Quality & Speed Gate

## Scope
- `product.selected_bf16_result` (`NumericalChange::kBf16ProductInputAndResult`) for GGUF INT8 MMA routed-MoE down projections with executed down-result evidence (`Q4_K`, `Q6_K`, `IQ4_NL`) emitting `GGML_TYPE_BF16` directly into `MoeCombineKernel` (`bf16_moe_down`). Other INT8 MMA encodings (`Q2_K`, `Q3_K`, `Q5_K`, `Q8_0`, `IQ4_XS`) remain ungranted pending executed down-result accuracy evidence.
- Combined with single-launch fused `Q4_K`/`Q8_0`/`Q5_K`/`Q6_K`/`Q2_K`/`Q3_K`/`IQ4_XS`/`IQ4_NL` `MulMatIdGlu -> Q8_1_MMQ` epilogue and `ne[0] % 128 == 0` unlock for `MulMatIdQCompactPrequantFits` (`QK = 32` down weights such as `IQ4_NL` at `F = 640`).

## Unit & Kernel Audits (`spark-b`, NVIDIA GB10 `sm_121a`)
- `ggml_ext_ops_test --gtest_filter="*MulMatIdQBf16*:*MulMatIdQPair*:*Mmq*:*Moe*:*Glu*:*Q4K*:*Q80*"`: **19/19 passed** (`Q4_K`/`Q6_K`, `Q8_0`/`Q4_K`, `IQ2_S`/`IQ4_NL` `inter=384` all `NMSE < 1e-4` vs F32 reference).
- `ggml_lower_qwen38_test`: **57/57 passed**.
- `ggml_pdl_order_gpu_test`: **8/8 passed**.
- `component_admission_test`: **passed**.
- `tools/pdl_audit.py`: **70 functions audited, 0 violations, 0 warnings**.
- `cuobjdump --dump-resource-usage`: **0 new spills** (`q4k_q80_int8_mma.cu.o` and `iq4_int8_mma.cu.o` `STACK:0 LOCAL:0`).

## Matched Interleaved ABBA (`888bd458` vs Wave 37C, `spark-b`, `A1/B1/B2/A2`)

### `ornith-1.5-35b-a3b-q4km` (40L, 256E, U=8, `Q4_K` gate/up, `Q4_K`/`Q6_K` down)
- `greedy_ok=true` on all 4 arms (`A1`, `B1`, `B2`, `A2`).

| Cell | `888bd458` mean (A1 / A2) | Wave 37C mean (B1 / B2) | Delta |
| --- | ---: | ---: | ---: |
| `prefill_2k` | 4770.95 (4794.77 / 4747.14) | **5232.66** (5220.19 / 5245.14) | **+9.68%** |
| `prefill_8k` | 5301.30 (5323.23 / 5279.37) | **5817.71** (5846.39 / 5789.03) | **+9.74%** |
| `decode_2k` | 94.94 (95.02 / 94.85) | 94.67 (94.82 / 94.53) | -0.27% |
| `decode_8k` | 88.61 (89.13 / 88.09) | 88.82 (88.64 / 89.00) | +0.24% |
| `c1_decode` | 95.30 (95.45 / 95.15) | 95.10 (95.17 / 95.03) | -0.21% |
| `c4_decode` | 210.60 (211.04 / 210.17) | 209.57 (209.69 / 209.45) | -0.49% |
| `c1_wall_tok_s` | 79.78 (79.98 / 79.59) | 80.15 (80.29 / 80.01) | +0.46% |
| `c4_wall_tok_s` | 147.01 (147.38 / 146.65) | 148.39 (148.58 / 148.20) | +0.94% |

### `qwen3.8-flash-next-ud-iq3xxs` (48L, 512E, U=10, `IQ2_S`/`IQ3_S` gate/up, `IQ4_NL` down)
- `greedy_ok=true` on all 4 arms (`A1`, `B1`, `B2`, `A2`).

| Cell | `888bd458` mean (A1 / A2) | Wave 37C mean (B1 / B2) | Delta |
| --- | ---: | ---: | ---: |
| `prefill_2k` | 1561.80 (1568.92 / 1554.67) | **1615.92** (1609.21 / 1622.63) | **+3.47%** |
| `prefill_8k` | 1791.65 (1804.03 / 1779.27) | **1850.10** (1851.55 / 1848.65) | **+3.26%** |
| `decode_2k` | 37.72 (37.68 / 37.76) | 37.67 (37.81 / 37.52) | -0.15% |
| `decode_8k` | 36.80 (36.73 / 36.87) | 36.70 (36.66 / 36.74) | -0.27% |
| `c1_decode` | 38.11 (38.18 / 38.05) | 38.15 (38.13 / 38.17) | +0.09% |
| `c4_decode` | 92.10 (91.69 / 92.51) | 92.43 (92.31 / 92.54) | +0.35% |
| `c1_wall_tok_s` | 30.95 (31.02 / 30.88) | 31.10 (31.08 / 31.12) | +0.48% |
| `c4_wall_tok_s` | 63.20 (63.14 / 63.26) | **64.12** (64.11 / 64.14) | **+1.46%** |
