<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 U7c: Schedule Products Cross-Family Screen and Capability Enablement

## Scope and Prospective Protocol

- **Date:** 2026-10-31
- **Prospective protocol:** `/tmp/protocol-u7c-schedule-products.md`
  (SHA-256 `c2bce0255fe9d840631a4486e0f871fa4eef9b03311b63b87294cec240681bce`,
  registered before timing and runtime measurements).
- **Plan item:** `docs/plan.md` **U7c** ("screen the schedule products
  (`compact_experts`, `pair_experts`, `pair_glu`, `pair_glu_q8`,
  `vector_floats`, `d2r_experts`; only DeepSeek and DSpark enable them, and
  `dense_pair` also the generic dense decoders) on Gemma 26B-A4B GGUF,
  Qwen3.8 GGUF and NVFP4 and DeepSeek under D-085, and enable each by
  capability where it does not lose; per-mapping settings remain only for
  measured exceptions; `d2r` is not bit-identical and takes the same-quality
  check (rule 11).").

### Schedule Products Under Review

| Product choice | Lowering implementation(s) | Eligible shapes / encodings | Arithmetic contract |
| --- | --- | --- | --- |
| `compact_experts` | `llmp.mul_mat_id.mmq_compact`, `llmp.mul_mat_id.mmq_pair_compact` | `GGML_OP_MUL_MAT_ID` at `rows >= compact_expert_min_rows` (default `2048`) on MMQ-routed quantized weights | Bit-identical to uncompacted MMQ (`ExpectSameBytes`) |
| `pair_experts` | `llmp.mul_mat_id.mmq_pair`, `llmp.mul_mat_id.mmq_pair_compact` | Paired `gate_exps` + `up_exps` `MUL_MAT_ID` sharing input and routing IDs (`n_expert_used <= 32`) | Bit-identical to separate `MUL_MAT_ID` (`ExpectSameBytes`) |
| `pair_glu` | `llmp.mul_mat_id.mmq_pair_glu` | Paired `IQ2_XXS` or `IQ2_XS` `gate_exps` + `up_exps` followed by SwiGLU (`rows >= 256`, `N % 2 == 0`) | Bit-identical to separate `mmq_pair_compact` + `ggml_swiglu_split` |
| `pair_glu_q8` | `llmp.mul_mat_id.mmq_pair_glu_q8` | Paired `IQ2_XXS` `gate_exps` + `up_exps` + SwiGLU when every reader is a `d2r_experts` `Q2_K` down product | Writes `Q8_1` directly for `llmp.mul_mat_id.q2_k_d2r`; inert unless `d2r_experts` is active |
| `dense_pair` | `llmp.mul_mat.mmq_pair_dense` | Adjacent multi-row (`rows >= 64`) dense quantized `GGML_OP_MUL_MAT` sharing `src[1]` (2 paired outputs) | Bit-identical to separate `GGML_OP_MUL_MAT` (`ExpectSameBytes`) |
| `d2r_experts` | `llmp.mul_mat_id.q2_k_d2r` | `Q2_K` `MUL_MAT_ID` (`rows >= 64`, `K % 256 == 0`, `N % 128 == 0`, `n_expert_used <= 8`, `sm_121`) | Non-bit-identical (different reduction order; NMSE ~`2.1e-7`, Rule 11 opt-in) |
| `vector_floats` | `llmp.mul_mat.mmvf_rows` | Multi-row (`rows <= 8`) `F32`/`F16`/`BF16` `MUL_MAT` with `N <= 512`, `K % 32 == 0` | Bit-identical per-column reduction order (`ExpectSameBytes`) |

Note on **Qwen3.8 NVFP4**: its routed experts (`NVFP4` weights) are claimed by
`moe_experts` (`llmp.moe.cutlass` / `llmp.moe.gemv_nvfp4`) during planner
pattern matching, and its dense attention/GDN projections are `MXFP8`
(`llmp.mul_mat.mxfp8`), so GGML `MUL_MAT_ID` MMQ and `dense_pair` do not match
those nodes; only `vector_floats` reaches its float router (`[2560, 512]`,
`BF16`).

---

## Part A: Operator-Level Cross-Family Screen (`spark`)

- **Host:** `spark` (`NVIDIA GB10`, `sm_121`)
- **Harness:** `TEST_F(GgmlExtOpsTest, ScheduleProductsCrossFamilyScreen)` in
  `tests/unit/ggml_ext_ops_test.cc`
- **Method:** 2 warmup iterations + 9 alternating A/B samples per row with a
  512 MiB L2 displacement scrub before every timed launch and `ExpectSameBytes`
  bit-identity verification against the baseline launch.

### 1. Qwen3.8 GGUF MoE Shapes (`E = 512, used = 10, K = 2560, N = 640`)

| Weight encoding (`gate/up`) | Rows (`T`) | Routing distribution | `pair_experts` (`us` vs base, ratio) | `compact_experts` (`us` vs base, ratio) | `pair_compact` (`us` vs base, ratio) | Bit-identical |
| --- | ---: | --- | --- | --- | --- | --- |
| `IQ3_S` | 2048 | `populated` | `9701.54` vs `9726.69` (`0.9974`) | `7962.24` vs `10253.06` (`0.7766`) | `7462.72` vs `10465.98` (`0.7130`) | PASS |
| `IQ3_S` | 2048 | `concentrated` | `5136.10` vs `5592.80` (`0.9183`) | `3069.63` vs `5597.92` (`0.5484`) | `2522.82` vs `5603.07` (`0.4503`) | PASS |
| `IQ3_S` | 4096 | `populated` | `13177.63` vs `14513.89` (`0.9079`) | `10640.06` vs `14818.02` (`0.7180`) | `8996.58` vs `14255.07` (`0.6311`) | PASS |
| `IQ3_S` | 4096 | `concentrated` | `10761.95` vs `12207.65` (`0.8816`) | `6402.75` vs `12092.77` (`0.5295`) | `5094.11` vs `11679.71` (`0.4362`) | PASS |
| `IQ2_S` | 2048 | `populated` | `10658.50` vs `11051.81` (`0.9644`) | `8802.02` vs `10436.22` (`0.8434`) | `8962.34` vs `10927.81` (`0.8201`) | PASS |
| `IQ2_S` | 2048 | `concentrated` | `5167.84` vs `5705.38` (`0.9058`) | `3583.68` vs `5799.81` (`0.6179`) | `3030.75` vs `5709.50` (`0.5308`) | PASS |
| `IQ2_S` | 4096 | `populated` | `13856.54` vs `15097.76` (`0.9178`) | `10921.92` vs `14667.62` (`0.7446`) | `10193.60` vs `14744.29` (`0.6914`) | PASS |
| `IQ2_S` | 4096 | `concentrated` | `10955.49` vs `12164.83` (`0.9006`) | `7410.78` vs `11882.30` (`0.6237`) | `6076.10` vs `12336.83` (`0.4925`) | PASS |

| Weight encoding (`down`, `K = 640, N = 2560`) | Rows (`T`) | Routing distribution | `compact_experts` (`us`) | Baseline (`us`) | Ratio | Bit-identical |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| `IQ4_NL` | 2048 | `populated` | `4762.14` | `7363.26` | `0.6467` | PASS |
| `IQ4_NL` | 2048 | `concentrated` | `2284.19` | `6087.36` | `0.3752` | PASS |
| `IQ4_NL` | 4096 | `populated` | `6671.04` | `12040.93` | `0.5540` | PASS |
| `IQ4_NL` | 4096 | `concentrated` | `4492.99` | `12737.22` | `0.3527` | PASS |

### 2. Gemma 4 26B-A4B MoE Shapes (`E = 128, used = 8, K = 2816, N = 1408` Merged `gate_up` and `K = 704, N = 2816` `down`)

Note: Gemma 4 26B-A4B stores a single merged `ffn_gate_up_exps` tensor per
layer (`[2816, 1408, 128]`), so `compact_experts` (`llmp.mul_mat_id.mmq_compact`
for both `ffn_gate_up_exps` and `ffn_down_exps`) is the active product choice.

| Projection & encoding | Rows (`T`) | Routing distribution | `compact_experts` (`us`) | Baseline (`us`) | Ratio | Bit-identical |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| `gate_up Q4_K` (`[2816, 1408, 128]`) | 1024 | `populated` | `2553.57` | `3429.02` | `0.7447` | PASS |
| `gate_up Q4_K` (`[2816, 1408, 128]`) | 1024 | `concentrated` | `1156.80` | `1824.48` | `0.6340` | PASS |
| `gate_up Q4_K` (`[2816, 1408, 128]`) | 2048 | `populated` | `3206.88` | `5183.33` | `0.6187` | PASS |
| `gate_up Q4_K` (`[2816, 1408, 128]`) | 2048 | `concentrated` | `2326.21` | `3476.16` | `0.6692` | PASS |
| `gate_up Q8_0` (`[2816, 1408, 128]`) | 1024 | `populated` | `3718.88` | `4620.99` | `0.8048` | PASS |
| `gate_up Q8_0` (`[2816, 1408, 128]`) | 1024 | `concentrated` | `1139.42` | `1901.28` | `0.5993` | PASS |
| `gate_up Q8_0` (`[2816, 1408, 128]`) | 2048 | `populated` | `4364.00` | `6506.34` | `0.6707` | PASS |
| `gate_up Q8_0` (`[2816, 1408, 128]`) | 2048 | `concentrated` | `2151.14` | `3775.17` | `0.5698` | PASS |
| `down Q8_0` (`[704, 2816, 128]`) | 1024 | `populated` | `2136.10` | `2520.80` | `0.8474` | PASS |
| `down Q8_0` (`[704, 2816, 128]`) | 1024 | `concentrated` | `1014.50` | `1382.08` | `0.7340` | PASS |
| `down Q8_0` (`[704, 2816, 128]`) | 2048 | `populated` | `2821.86` | `4103.90` | `0.6876` | PASS |
| `down Q8_0` (`[704, 2816, 128]`) | 2048 | `concentrated` | `1848.03` | `3176.03` | `0.5819` | PASS |

### 3. `dense_pair` (`llmp.mul_mat.mmq_pair_dense`) Across Families

| Family and operator shape | Encoding | Rows (`T`) | `dense_pair` (`us`) | Baseline (`us`) | Ratio | Bit-identical |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Qwen3.8 GDN (`K=2560, N={8192,4096}`) | `Q8_0` | 4096 | `3987.36` | `4222.66` | `0.9443` | PASS |
| Qwen3.8 Full-Attn (`K=2560, N={8192,512}`) | `Q8_0` | 4096 | `2894.53` | `3155.65` | `0.9173` | PASS |
| Qwen3.8 Shared-Exp (`K=2560, N={640,640}`) | `Q8_0` | 4096 | `698.08` | `945.89` | `0.7380` | PASS |
| Qwen3.8 Shared-Exp (`K=2560, N={640,640}`) | `Q6_K` | 4096 | `808.64` | `1064.64` | `0.7595` | PASS |
| Gemma4 26B Attn (`K=2816, N={4096,2048}`) | `Q4_K` | 1024 | `665.25` | `725.73` | `0.9167` | PASS |
| Gemma4 26B Attn (`K=2816, N={4096,2048}`) | `Q8_0` | 1024 | `686.78` | `742.98` | `0.9244` | PASS |
| Gemma2 Attn (`K=3584, N={4096,2048}`) | `Q8_0` | 128 | `242.40` | `254.69` | `0.9518` | PASS |
| Gemma2 FFN (`K=3584, N={14336,14336}`) | `Q8_0` | 128 | `779.90` | `793.31` | `0.9831` | PASS |
| Gemma3 Attn (`K=5376, N={4096,2048}`) | `Q4_0` | 128 | `219.84` | `232.13` | `0.9471` | PASS |
| Gemma4 31B FFN (`K=5376, N={21504,21504}`) | `Q4_K` | 256 | `1645.28` | `1787.62` | `0.9204` | PASS |

### 4. `vector_floats` (`llmp.mul_mat.mmvf_rows`) at 4 and 8 Rows

| Router shape | Weight encoding | Rows (`T`) | `mmvf_rows` (`us`) | Baseline (`us`) | Ratio | Bit-identical |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Qwen3.8 router (`K=2560, N=512`) | `BF16` | 4 | `34.50` | `33.47` | `1.0306` | PASS |
| Qwen3.8 router (`K=2560, N=512`) | `BF16` | 8 | `36.58` | `33.50` | `1.0917` | PASS |
| Qwen3.8 router (`K=2560, N=512`) | `F16` | 4 | `33.47` | `30.43` | `1.0999` | PASS |
| Qwen3.8 router (`K=2560, N=512`) | `F16` | 8 | `35.55` | `30.43` | `1.1682` | PASS |
| Gemma4 26B router (`K=2816, N=128`) | `BF16` | 4 | `13.02` | `14.05` | `0.9271` | PASS |
| Gemma4 26B router (`K=2816, N=128`) | `BF16` | 8 | `16.10` | `16.06` | `1.0020` | PASS |
| Gemma4 26B router (`K=2816, N=128`) | `F16` | 4 | `12.00` | `14.05` | `0.8542` | PASS |
| Gemma4 26B router (`K=2816, N=128`) | `F16` | 8 | `16.10` | `16.10` | `1.0000` | PASS |

Because `vector_floats` regresses Qwen3.8's `K=2560, N=512` router by `+3.1%` to
`+16.8%` at 4–8 rows (`1.0306x`–`1.1682x`) and earlier regressed Qwen3.8 GGUF
C4 waves in T20 (`docs/experiments/qwen38-gguf-router-wave/README.md`),
`vector_floats` remains default-off (`false`) in `ProductPolicy` and enabled
explicitly on `deepseek4` and `dflash` where 16-row verify waves benefit.

---

## Part B: End-to-End 8K Runtime Confirmation (`spark-b`)

- **Host:** `spark-b` (`NVIDIA GB10`, `sm_121`)
- **Protocol:** 3-pair alternating `AB/BA/AB` (`llmp-runtime chat`, `C1`,
  26,000-character prompt from `docs/ideation.md`, 32 greedy output tokens).
- **Binary SHA-256s:**
  - Arm A (`Old` baseline at `e1e6a561`):
    `cf63c776f0db48bcaaeef52fe723238c7b7f316c6f750afec092d0aa2119bdaa`
  - Arm B (`New` with default-on `compact_experts`, `dense_pair`,
    `pair_experts`, `pair_glu`, `pair_glu_q8`):
    `c3f62284a13ccfeb81154d9b951d98216fcf52ea4714d0310e9972d07c1dfa87`
  - Arm C (`New` + `compact_expert_min_rows 1024` in `src/spec/mappings/gemma4.cc`):
    `364776e5972ce58a344d7b32587b14c58a96e551331e0913fbba410927daf8d7`

### 1. Qwen3.8 GGUF (`b31c469e0fc129765fa91ce541cc1639661aa9bcb1ee5b885b8ffc33b6cc21c8`, `prefill_chunk = 4096`, `7,935` Prompt Tokens)

| Pair (order) | Arm A `prefill_s` | Arm B `prefill_s` | Prefill ratio (`B/A`) | Arm A `decode_tok_s` | Arm B `decode_tok_s` | Decode latency ratio | Arm A `wall_tok_s` | Arm B `wall_tok_s` | Wall latency ratio (`A/B`) | Greedy 32-token SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Pair 1 (`AB`) | `6.8271` | `6.0156` | `0.8811` | `33.72` | `33.48` | `1.0073` | `4.13` | `4.61` | `0.8961` | `9cebb8e7…` == `9cebb8e7…` |
| Pair 2 (`BA`) | `6.8336` | `6.0040` | `0.8786` | `33.75` | `33.39` | `1.0108` | `4.12` | `4.61` | `0.8942` | `9cebb8e7…` == `9cebb8e7…` |
| Pair 3 (`AB`) | `6.8705` | `5.9987` | `0.8731` | `33.66` | `33.31` | `1.0106` | `4.10` | `4.62` | `0.8897` | `9cebb8e7…` == `9cebb8e7…` |
| **Median** | **`6.8336`** | **`5.9987`** | **`0.8786` (−12.14%)** | **`33.72`** | **`33.39`** | **`1.0106`** | **`4.12`** | **`4.62`** | **`0.8942` (+11.83% tok/s)** | **100% bit-identical** |

### 2. Gemma 4 26B-A4B GGUF (`a1f1c523b126353f0d186dff0602f91651b05d65118006ed48958ae4f275e9e1`, `prefill_chunk = 1024`, `7,402` Prompt Tokens)

At the default `compact_expert_min_rows = 2048` (Arm B), Gemma 4 26B-A4B's
`prefill_chunk = 1024` only triggers `dense_pair`, leaving `MUL_MAT_ID` on
uncompacted MMQ (`prefill_s` median `2.3969 s` vs `2.3742 s`, ratio `1.0096`).
Adding `compact_expert_min_rows 1024` to the MoE (`kPolicyExperts`) rules in
`src/spec/mappings/gemma4.cc` (Arm C) activates `llmp.mul_mat_id.mmq_pair_compact`
and `llmp.mul_mat_id.mmq_compact` on every 1,024-row prompt chunk:

| Run | Arm A (`Old`) `prefill_s` | Arm B (`min_rows 2048`) `prefill_s` | Arm C (`min_rows 1024`) `prefill_s` | Arm A `decode_tok_s` | Arm C `decode_tok_s` | Arm A `wall_tok_s` | Arm C `wall_tok_s` | Greedy 32-token SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Run 1 | `2.3460` | `2.3912` | `2.2414` | `50.11` | `48.82` | `10.79` | `11.12` | `ed4d89a7…` |
| Run 2 | `2.3856` | `2.3969` | `2.2339` | `48.86` | `48.84` | `10.59` | `11.15` | `ed4d89a7…` |
| Run 3 | `2.3742` | `2.4200` | `2.2490` | `48.78` | `48.81` | `10.62` | `11.09` | `ed4d89a7…` |
| **Median** | **`2.3742`** | **`2.3969`** | **`2.2414` (−5.27%)** | **`48.86`** | **`48.82`** | **`10.62`** | **`11.12` (+4.38% tok/s)** | **100% bit-identical** |

---

## Capability and Policy Decisions

1. **Default-on in `planner::ProductPolicy` (`src/planner/policy.h`):**
   - `compact_experts = true`
   - `dense_pair = true`
   - `pair_experts = true`
   - `pair_glu = true`
   - `pair_glu_q8 = true`
   - `d2r_experts = false` (non-bit-identical reduction order; Rule 11 opt-in)
   - `vector_floats = false` (measured regression on `K=2560, N=512` routers;
     opt-in on `deepseek4`/`dflash`)
2. **Canonical policy syntax (`src/planner/policy.cc`):**
   - Added `no_product <choice>` to allow explicit per-mapping or diagnostic
     opt-out of any default-on product choice while `FormatPolicy` emits only
     non-default directives (`no_product` for default-on choices when disabled;
     `product` for default-off choices when enabled).
3. **Lowering guard (`src/kernels/ggml/lower.cc`):**
   - Guarded `vector_floats` (`llmp.mul_mat.mmvf_rows`) selection in `lower.cc`
     with `CheckMulMatVecFRows(node)` so an unsupported shape falls back cleanly
     to cuBLAS/MMF rather than failing post-lowering validation.
4. **Mapping cleanup (`src/spec/mappings/dsv4.h`, `rules.h`, `gemma4.cc`):**
   - Removed redundant `product compact_experts`, `product pair_experts`,
     `product pair_glu`, `product pair_glu_q8`, and `product dense_pair` lines
     from `dsv4.h` and `rules.h`; retained `product d2r_experts` and
     `product vector_floats` on `deepseek4`/`dflash`.
   - Added `compact_expert_min_rows 1024` to the three MoE (`kPolicyExperts`)
     policy rules in `src/spec/mappings/gemma4.cc`.
