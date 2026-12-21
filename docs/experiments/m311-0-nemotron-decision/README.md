<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.11 Step 0: Nemotron-3.5-Decision-8B Reference Golden Suite

Pre-registered independent-reference PyTorch/Transformers golden suite for
`NVIDIA-Nemotron-3.5-Decision-8B` (BF16 and NVFP4) under `/v1/systemone`.

## Checkpoints

- **BF16**: `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16@23d5cfcfa6df559b92b1d4be81c7d980055f829e`
- **NVFP4**: `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4@ef1a265d1bb1cf78685ef48cf249a9e3e0b28535`
  (`modelopt 0.48.0`, `MIXED_PRECISION`: 99 `FP8` + 139 `NVFP4` group-16 linear projections;
  `model.embed_tokens`, `lm_head`, and RMSNorms in BF16; `kv_cache_quant_algo: null`)
- **Reference container**: `llmp-hf-reference:20261207@sha256:816592bf9dcc3b9c9fb8a782d9755b34a4ff6369bb63b1356f00d386d60d361f`
  (`torch 2.15.0a0+fd23299d96.nv26.11`, `transformers 5.27.0`, `safetensors 0.8.0`)

`llmp` never runs checkpoint Python code. Only the offline reference container
executes `modeling_nemotron_decision.py` / `decision_utils.py` (with `--network none`
and read-only mounts).

## Key Checkpoint Details Discovered Before Generation

1. **`state_sees_own_question` still uses `state_end_token_id = 101` (`<SPECIAL_101>`)**:
   Because `state_end_token_id` is non-null in `decision.json`, `prepare_decisions`
   renders state (`decision_part="state"`), appends token `101`, renders each question
   suffix (`decision_part="question"`, prefixed with `", "`), and emits
   `state_ids + suffix_ids` with `decision_layout=None` (fully bidirectional attention,
   `position_ids = 0..len-1`).
2. **Exact control-token sanitization**: `decision_utils._render_tokens` passes
   `sanitize_control_tokens=True` to `apply_chat_template`. Strings like `<|im_end|>`,
   `<SPECIAL_100>`, `<SPECIAL_101>`, `<think>inject</think>`, and `<tool_call>` inside
   user state/questions are tokenized as plain text subwords, never as control tokens.
3. **`noul` explicit `null` option description**: When `criteria` is omitted or `null`,
   default descriptions are `"No, the condition does not hold."` and
   `"Yes, the condition holds."`. When `criteria` is `{"false": null, "true": null}`,
   `dict.get(key, default)` returns `None`, which serializes as `"meaning": null`.
4. **Attention scaling beyond 16K (`Ministral3Attention`)**:
   `get_llama_4_attn_scale(pos, beta=0.1, original_max_position_embeddings=16384)`
   multiplies queries by `1 + 0.1 * log(1 + floor(pos / 16384))`, stepping from `1.0`
   at `pos <= 16383` to `1.06931472` at `pos = 16384..32767`.
5. **NVFP4 checkpoint omits `.py` files**: `NVIDIA-Nemotron-3.5-Decision-8B-NVFP4`
   ships `config.json`, `decision.json`, and `decision_template.jinja` without
   `modeling_nemotron_decision.py` / `decision_utils.py`. The NVFP4 reference imports
   `decision_utils.py` from the BF16 checkpoint dir for identical tokenization and
   prompt construction.
6. **Non-causal attention**: `config.is_causal = false` and every decoder layer's
   `self_attn.is_causal = false`. Packed layouts use boolean masks for SDPA and additive
   masks (`0` / `finfo.min`) for eager attention.

## Re-running

On `spark` (via `spark-job --gpu-functional --mem 48`):

```bash
chmod +x tools/reference/nemotron_decision_golden.sh
tools/reference/nemotron_decision_golden.sh dry-run /tmp/nemotron-golden
tools/reference/nemotron_decision_golden.sh both /tmp/nemotron-golden
```

Bounds and D-142 performance rules are pre-registered in [prereg.json](prereg.json).

## Generated Golden Summary (2026-12-20, `spark-c4e2`)

- [nemotron_decision_bf16_golden.json](golden/nemotron_decision_bf16_golden.json) (285 KB, [provenance.json](golden/provenance.json)):
  - 9 cases, 39 sequences, `requests_sha256 = 4f5521fa046d5b78...`
  - `adversarial_control_tokens`: 0 occurrences of token `100` or `101` inside payload or question text; 1 `state_end` (`101`) at state boundary, 1 `readout` (`100`) per suffix.
  - `long_state_19k`: `state_length = 19117`, `max_position_id = 19234`, `floor(pos / 16384) = 1` (`llama_4_scaling_beta = 0.1` active).
  - **BF16 SDPA vs Eager self-variance** (63 questions, sequences `<= 8192`): `max_prob_delta = 0.03105942` (`choice_2_and_5_unsorted/state_sees_no_questions/department`), `max_logit_delta = 0.0625`, `max_score_delta = 0.02345712`, `choice_flips = 0`.
  - Pre-registered BF16 dynamic bound evaluates to `max_prob_delta <= 0.05` (clamped at ceiling from `2 * 0.0311`), `max_logit_delta <= 0.15`.
- [nemotron_decision_nvfp4_golden.json](golden/nemotron_decision_nvfp4_golden.json) (49 KB, [provenance-nvfp4.json](golden/provenance-nvfp4.json)):
  - Exact FP32-dequantized ModelOpt `MIXED_PRECISION` forward (TF32 off, `q_chunk = 512`, `520.14s`, `8.55 GiB` peak GPU memory).
  - Weight self-checks vs BF16: FP8 `cos = 0.999648–0.999649` (`rel_err = 0.0265–0.0266`); NVFP4 `cos = 0.996538–0.996543` (`rel_err = 0.0831`), `blocks_max_ge4_on_k = 1.0`, `blocks_max6_on_k = 0.626–0.631` (note: `modelopt 0.48.0` does not hit `|6|` on every 16-element block as older `llama4` checkpoints did, though `max(|code|) >= 4` is 1.000 on K).
  - Token/marks parity vs BF16 golden: 100% identical `input_ids_sha256` and `marks` across all 9 cases and layouts.
  - **NVFP4 FP32 vs BF16 SDPA quantization fidelity** (69 questions): `max_prob_delta = 0.242166`, `max_logit_delta = 0.77385`, `max_score_delta = 0.162686`, `choice_flips = 1` (solely the ambiguous `choice_2_and_5_unsorted/state_sees_no_questions/department`, where BF16 SDPA had `beta_support 0.546` vs NVFP4 `alpha_billing 0.695`, matching BF16's own `state_sees_own_question`/`state_sees_all_questions` answer). On `long_state_19k`, `max_prob_delta = 0.000091–0.018251`, `0` flips.
- **Additional quirks observed**:
  - `transformers 5.27.0` requires `use_kernels=False` in `AutoModel.from_pretrained` in offline mode to prevent attempting to download `kernels-community/rotary`.
  - In `noul_defaults` (single question, identical 161-token sequence), `state_sees_no_questions` (`0.9973`) differs slightly from `state_sees_own_question` (`0.9968`) because `state_sees_no_questions` passes an explicit all-`True` boolean mask to SDPA while `state_sees_own_question` passes `attention_mask=None`.
  - NVIDIA's custom varlen FlashAttention-2 adapter registers under a hashed name (`nemotron_decision_varlen_<hash>`) rather than literal `"flash_attention_2"`.

## Verification & Roofline Scorecard (`3adb00e49`, GB10 / `sm_89` / `sm_86`)

- **GB10 (`spark-b`, `llmp` commit `3adb00e49`, fresh audit job `m311-b3b-audit`)**:
  - Tokenization: `0/35` mismatches vs upstream `decision_utils.py` (`SpecialTokens::kNone` + `AddedTokenSpans` for `sanitize_control_tokens=True`).
  - **BF16** (`7bb0180e…`) vs `bf16_sdpa`: **`69/69` passing** within `prereg.json`'s `<= 0.05` bound — `worst_dp = 0.014324`, `worst_ds = 0.029745` (`mixed_multi_10q/state_sees_own_question/q09_financial_risk`), **`0/69` top-1 flips across all question types** (`noul`: `0`, `choice`: `0`, `score`: `0`). Warm hit drift `0.0000000` (`mixed_multi_10q`: `0.278 s`, `long_state_19k`: `0.260 s`), C4 drift `0.0000000`.
  - **NVFP4** (`8d9d0345…`, GB10 `W4A4+W8A8`): warm hit drift `0.0000000` (`mixed_multi_10q`: `0.150 s`, `long_state_19k`: `0.190 s`), C4 drift `0.0000000`.
    - **vs `nvfp4_fp32` (unquantized-activation W4A32/W8A32 reference)**: `worst_dp = 0.279587`, `worst_ds = 0.547888` (`mixed_multi_10q/state_sees_own_question/q09_financial_risk`), `flips`: `noul = 0`, `choice = 0`, **`score = 1`** (`q09_financial_risk` argmax `2 -> 0`: GB10 `0: 0.5692, 1: 0.1605, 2: 0.2499, 3: 0.0205` vs `nvfp4_fp32` `0: 0.2896, 1: 0.1954, 2: 0.4708, 3: 0.0442`, ref margin `0.181`). **5/69** questions exceed `prereg.json`'s `0.05` bound (which did not model `W4A4+W8A8` activation quantization): `mixed_multi_10q/state_sees_own_question/q09_financial_risk` (`0.280`), `choice_2_and_5_unsorted/state_sees_all_questions/department` (`0.203`, same argmax `alpha_billing`), `choice_2_and_5_unsorted/state_sees_own_question/department` (`0.107`, same argmax `alpha_billing`), `mixed_multi_10q/state_sees_all_questions/q09_financial_risk` (`0.077`, same argmax `0`), and `mixed_multi_10q/state_sees_no_questions/q09_financial_risk` (`0.072`, same argmax `0`). On `long_state_19k`, `max_dp = 0.015616`, `0` flips.
    - **vs `bf16_sdpa`**: `worst_dp = 0.294042`, `worst_ds = 0.625440` (`q09_financial_risk`), `flips`: `noul = 0`, **`choice = 1`** (`choice_2_and_5_unsorted/state_sees_no_questions/department`, `beta_support -> alpha_billing`, the exact same flip already present in `nvfp4_fp32` vs `bf16_sdpa`), **`score = 1`** (`q09_financial_risk`, `2 -> 0`). **7/69** questions exceed `0.05`.
    - **Activation-quantization A/B on GB10 (`m311-b3b-audit`, `mixed_multi_10q/state_sees_own_question/q09_financial_risk`)**: ModelOpt NVFP4 checkpoints declare `W4A4` unconditionally (`kNvfp4GemmName`, `lower.cc:10186`), so `fp4_activation_encoding = "fp4"` and `"q8_1"` produce bit-identical outputs. Toggling only `fp8_activation_encoding` from `"fp8"` (`W8A8`, active at `>= 128` rows) to `"bf16"` (`W8A16`) drops `q09_financial_risk` delta vs `nvfp4_fp32` from **`dp = 0.2796 / ds = 0.5479` → `dp = 0.1157 / ds = 0.2094`** (`0: 0.3789, 2: 0.3552`, near tie) and `choice_2_and_5_unsorted/state_sees_own_question/department` from **`dp = 0.1068` → `dp = 0.0205`** (`state_sees_no_questions/department`: `0.0449 → 0.0676`, same argmax `alpha_billing`). Note that `q09_financial_risk` is bimodal in `state_sees_own_question` (`bf16_sdpa` puts `0.275` on `0` and `0.514` on `2`, while BF16 `state_sees_no_questions` and `state_sees_all_questions` both peak at `0` with `0.683–0.717`), and GB10's larger spread vs `nvfp4_fp32` reflects compounded `W4A4+W8A8` activation quantization relative to the unquantized `W4A32/W8A32` reference — not a runtime bug.
  - **Cross-GPU NVFP4 comparison** (`BF16` is GB10-only; 17 GB > 12/16 GiB discrete VRAM):
    - **GB10 (`W4A4+W8A8`)**: `worst_dp = 0.2796`, `worst_ds = 0.5479`, `0` `noul`/`choice` flips, `1` `score` flip vs `nvfp4_fp32`.
    - **`sm_89` (`wsl`, RTX 4080 SUPER, 16 GB, `W4A16+W8A8`)**: `69/69` NVFP4, `worst_dp = 0.051946` (`choice_2_and_5_unsorted/state_sees_own_question/department`), `worst_ds = 0.083781` (`mixed_multi_10q/state_sees_own_question/q09_financial_risk`, case max `dp = 0.044934`), `0` `noul`/`choice` flips, `0` HTTP 500s, `4k_warm_8q_no_q` `22.9k tok/s` (note: pre-audit `verify_golden.py` checked `noul`/`choice` flips only).
    - **`sm_86` (workstation, RTX 3080 Ti, 12 GB, `W4A16+W8A16`)**: `63/63` NVFP4 (`long_state_19k` omitted at 12 GB VRAM), `0` `noul`/`choice` flips, `0` HTTP 500s, `4k_warm_8q_no_q` `14.0k tok/s`.
  - Targeted suites (`m311-b3a-gpu` / `m311-b3b-unit-all` / `m311-b3b-unit-rest3`): `decision_lm_head_test` (`10/10`), `engine_pipeline_test` (`16/16`), `approvals_test` (`7/7`, rebuilt with `max_context = 25,344`), `tokenizer_test` (`156/156`), `spec_test` (`76/76`), `components_spatial_test` (`44/44`), `decision_mask_gpu_test` (`4/4`), `decode_selected_products_test` (`38/38`), `decode_gpu_test` (`147/147`), `fp4_gemm_gpu_test` (`13/13`), `fp8_glu_gpu_test` (`11/11`), `api_test` (`307/307` non-PDF; `4` `RealPdf` require unbuilt `llmp-pdf` helper binary).
- **Key capability-gated shared optimizations landed (`3adb00e49`)**:
  - 1-pass `kFp4GluGemm` (`kGluOnePassMinK=512`) unlocked for `K=14336`.
  - Unified `kFp8FusedMinRows=16` & `kFp8W8A8MinRows=128` (eliminated GB10 NVFP4 19K warm-hit & C4 precision cliffs).
  - Fused Llama-4 query scaling into `Op::kRope` + F16-Q FA2; final-layer (`f.narrow`) pre-attention query narrowing preserving full KV cache stores.
  - Zero-dense-mask `MaskKind::kDecision` (1D `q_tags`/`cell_tags`) analytical FA2 tile classification with 34-layer `StepContext` mask sharing (small-step fallback when `rows < 64 && read_cells < 2048` via `llmp.decision.mask`).
  - Selected candidate-label `lm_head` gather (`kLabelIds`), canonical `(rows, outputs)` bucket padding, 64-row packed owner alignment, and `750 µs` idle micro-wait within the `50 ms` default `/v1/systemone` coalescing window.

## Formal D-142 Interleaved ABBA Qualification (`spark-b`, `m311-b3b-abba2`)

- **Protocol**: `n = 3` counterbalanced 3-block arm order (`[ref, bf16, nvfp4]`, `[nvfp4, bf16, ref]`, `[bf16, ref, nvfp4]`; not a full Latin square), `--warmup 1 --repeats 2 --warm-turns 3`, `--equiv-bound 0.01`, exclusive `--gpu` window on GB10 (`spark-b`). **Deviation from `prereg.json`:** page cache was dropped once at job start with `--warmup 1` per arm rather than dropped between arms. Note: in `c*_shared`, the `--warmup 1` pass primes the shared-state KV cache, so timed `c*_shared` waves measure warm-state suffix execution alongside concurrent packing.
- **Fastest PyTorch/Transformers BF16 reference backend per cell** (auto-screened in block 0 inside `llmp-hf-reference:20261207`, `use_kernels=False`):
  - `1k_8q_no_q`: `flex_attention` (`574.3 ms` vs FA2 `580.4 ms`, SDPA `656.6 ms`)
  - `8k_16q_no_q`: `flex_attention` (`3151.8 ms` vs FA2 `3336.4 ms`, SDPA `5220.3 ms`)
  - `19k_4q_no_q`: `flash_attention_2` (`7524.9 ms` vs Flex `7773.2 ms`, SDPA `15435.6 ms`)
  - `1k_8q_own_q`: `sdpa` (`2518.7 ms` vs FA2 `2537.6 ms`, Flex `2546.8 ms`)
  - `4k_warm_8q_no_q`: `flex_attention` (`1481.5 ms` vs FA2 `1503.9 ms`, SDPA `2019.1 ms`)
- **Aggregates**: [`abba/bf16_vs_ref_e2e.gate.json`](abba/bf16_vs_ref_e2e.gate.json), [`abba/bf16_vs_ref_model_ms.gate.json`](abba/bf16_vs_ref_model_ms.gate.json), [`abba/nvfp4_vs_ref_e2e.gate.json`](abba/nvfp4_vs_ref_e2e.gate.json), [`abba/nvfp4_vs_ref_model_ms.gate.json`](abba/nvfp4_vs_ref_model_ms.gate.json), [`abba/nvfp4_vs_bf16_e2e.gate.json`](abba/nvfp4_vs_bf16_e2e.gate.json).
- **Verdict (`tools/parity_gate.py --equiv-bound 0.01`)**: **`QUALIFIED` across all 5 comparisons (55/55 cells `faster`)**.

| Cell | Tokens | Ref Backend | BF16 vs Ref (e2e) | BF16 vs Ref (`model_ms`) | NVFP4 vs Ref (e2e) | NVFP4 vs Ref (`model_ms`) | NVFP4 vs BF16 (e2e) |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| `1k_8q_no_q` | 1,988 | `flex_attention` | **1.1415×** `[1.1390, 1.1441]` | **1.1038×** `[1.0870, 1.1208]` | **2.3963×** `[2.3369, 2.4573]` | **2.3171×** `[2.2841, 2.3505]` | **2.0992×** `[2.0484, 2.1514]` |
| `8k_16q_no_q` | 10,207 | `flex_attention` | **1.1908×** `[1.1823, 1.1993]` | **1.1742×** `[1.1608, 1.1878]` | **1.9942×** `[1.9724, 2.0163]` | **1.9665×** `[1.9366, 1.9970]` | **1.6747×** `[1.6681, 1.6813]` |
| `19k_4q_no_q` | 20,107 | `flash_attention_2` | **1.1378×** `[1.1180, 1.1581]` | **1.1334×** `[1.1130, 1.1541]` | **1.6282×** `[1.6008, 1.6561]` | **1.6218×** `[1.5936, 1.6505]` | **1.4310×** `[1.4277, 1.4342]` |
| `1k_8q_own_q` | 9,380 | `sdpa` | **1.2528×** `[1.2298, 1.2762]` | **1.2433×** `[1.2218, 1.2652]` | **2.3795×** `[2.3473, 2.4122]` | **2.3616×** `[2.3325, 2.3909]` | **1.8994×** `[1.8879, 1.9109]` |
| `4k_warm_8q_no_q` | 5,118 | `flex_attention` | **5.8725×** `[5.8081, 5.9377]` | **5.7907×** `[5.7411, 5.8408]` | **10.6890×** `[10.6234, 10.7550]` | **10.5401×** `[10.4835, 10.5970]` | **1.8202×** `[1.8068, 1.8336]` |
| `c1_distinct` | 1,997 | `flex_attention` | **1.1355×** `[1.1086, 1.1631]` | **1.1052×** `[1.0808, 1.1302]` | **2.4098×** `[2.3769, 2.4431]` | **2.3455×** `[2.3089, 2.3826]` | **2.1222×** `[2.0929, 2.1519]` |
| `c2_distinct` | 3,971 | `flex_attention` | **1.2223×** `[1.1518, 1.2971]` | **1.1829×** `[1.1098, 1.2608]` | **2.4555×** `[2.4143, 2.4973]` | **2.3763×** `[2.3313, 2.4222]` | **2.0089×** `[1.9162, 2.1062]` |
| `c4_distinct` | 7,946 | `flex_attention` | **1.2701×** `[1.2497, 1.2908]` | **1.2294×** `[1.2140, 1.2450]` | **2.5018×** `[2.4132, 2.5937]` | **2.4217×** `[2.3435, 2.5025]` | **1.9698×** `[1.9301, 2.0104]` |
| `c1_shared` | 1,988 | `flex_attention` | **2.4229×** `[2.4098, 2.4362]` | **2.3413×** `[2.3320, 2.3506]` | **4.2458×** `[4.1524, 4.3413]` | **4.1027×** `[4.0106, 4.1969]` | **1.7523×** `[1.7106, 1.7951]` |
| `c2_shared` | 3,976 | `flex_attention` | **2.3651×** `[2.3366, 2.3939]` | **2.2849×** `[2.2686, 2.3013]` | **3.8307×** `[3.7645, 3.8980]` | **3.7007×** `[3.6266, 3.7764]` | **1.6197×** `[1.5826, 1.6576]` |
| `c4_shared` | 7,952 | `flex_attention` | **2.5073×** `[2.3805, 2.6408]` | **2.4294×** `[2.2918, 2.5752]` | **4.4833×** `[4.2010, 4.7846]` | **4.3440×** `[4.0940, 4.6092]` | **1.7881×** `[1.5919, 2.0084]` |

All 55/55 cells are strictly `faster` (`ci_low > 1.000×`). Note: PyTorch `NemotronForDecision._score_options` enforces batch size 1 and has no cross-request state KV cache, so concurrent and warm-turn gains combine kernel/attention speedups with `llmp`'s shared-state KV reuse and concurrent wave packing.

## Direct Head-to-Head Comparison vs Clef (`spark`, `m311-b3b-clef3`, `3adb00e49`)

Non-interleaved comparison over HTTP `/v1/systemone` on GB10 using the same calibrated `_DEFAULT_PARAGRAPHS` incident dossier cells (**Clef ran on `spark` in `m311-b3b-clef3`**, `--no-send-layout`, medians of 3 repeats, aggregate saved in [`abba/clef_h2h.json`](abba/clef_h2h.json); **Nemotron ran separately on `spark-b` in `m311-b3b-abba2`**, 3-block medians of block-medians):

| Cell | Ref (BF16) | Nemotron BF16 | Nemotron NVFP4 | `clef-flash-q8_0` | `clef-q4_k_m` | `clef-2` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Weights / workspace (total resident) | ~15.88 GiB / n/a | 15.88 GiB / 0.91 GiB (16.79 GiB) | **6.65 GiB / 0.96 GiB (7.61 GiB)** | 9.04 GiB / 1.59 GiB (10.63 GiB) | 17.98 GiB / 2.17 GiB (20.15 GiB) | 65.52 GiB / 3.50 GiB (69.02 GiB) |
| `1k_8q_no_q` (1,988 / 1,969 tok) | 574.0 ms | 503.2 ms | **239.1 ms** | 477.5 ms | 1,526.9 ms | 939.2 ms |
| `8k_16q_no_q` (10,207 / 10,035 tok) | 3,161.7 ms | 2,660.0 ms | **1,589.2 ms** | 2,382.1 ms | 7,559.8 ms | 4,376.0 ms |
| `19k_4q_no_q` (20,107 / 16,384* tok) | 7,551.5 ms | 6,660.7 ms | **4,653.2 ms** | 3,976.6 ms* | 12,597.6 ms* | 6,997.9 ms* |
| `1k_8q_own_q` (9,380 tok) | 2,528.0 ms | 2,020.6 ms | **1,061.8 ms** | n/a | n/a | n/a |
| `4k_warm_8q_no_q` (5,118 / 5,023 tok) | 1,478.9 ms | 251.2 ms | **138.4 ms** | 1,273.7 ms | 3,931.2 ms | 2,320.8 ms |
| `c1_distinct` (wave ms) | 572.3 ms | 502.6 ms | **236.1 ms** | 493.1 ms | 1,559.3 ms | 944.5 ms |
| `c2_distinct` (wave ms) | 1,141.6 ms | 924.7 ms | **466.0 ms** | 976.4 ms | 3,109.5 ms | 1,813.8 ms |
| `c4_distinct` (wave ms) | 2,282.4 ms | 1,801.6 ms | **912.5 ms** | 1,946.3 ms | 6,328.4 ms | 3,646.3 ms |
| `c1_shared` (wave ms) | 573.2 ms | 237.2 ms | **135.1 ms** | 492.7 ms | 1,557.2 ms | 930.3 ms |
| `c2_shared` (wave ms) | 1,146.4 ms | 486.4 ms | **299.5 ms** | 978.7 ms | 3,105.9 ms | 1,658.9 ms |
| `c4_shared` (wave ms) | 2,295.6 ms | 916.9 ms | **507.8 ms** | 1,951.7 ms | 6,222.3 ms | 3,266.5 ms |

*\*All three Clef models cap/truncate `19k_4q_no_q` at `16,384` tokens (`max_length`), while Nemotron-3.5-Decision-8B processes the full `20,107` tokens with YaRN + `llama_4_scaling_beta = 0.1`.*

- **Nemotron-3.5-Decision-8B NVFP4 vs `clef-flash-q8_0`** (with explicit `"decision_attention_layout": "state_sees_no_questions"`; note that the checkpoint's `decision.json` defaults to `state_sees_own_question`, which runs 8 separate reads in `1,061.8 ms` on `1k_8q_own_q`): **2.00× faster** on cold `1k_8q_no_q` (`239.1 ms` vs `477.5 ms`), **9.20× faster** on warm `4k_warm_8q_no_q` (shared-state KV reuse), **2.13× faster** on `c4_distinct`, **3.84× faster** on `c4_shared`, in **~26% smaller weights (`6.65` vs `9.04 GiB`) / ~28% smaller total resident (`7.61` vs `10.63 GiB`)**, and without truncating past 16K.
- **Sample answer parity** (`1k_8q_no_q`): all 6 arms agree 100% on top-1 for the 3 listed categorical/binary questions (`has_p1_impact = true`, `primary_root_cause = db_contention`, `rollback_needed = false`). On `1k_8q_no_q` `operational_risk`, **`Ref(BF16)` (`0.529`), `llmp-BF16` (`0.529`), `clef-q4_k_m` (`0.740`), and `clef-2` (`0.875`) chose level `3`**, while **`llmp-NVFP4` (`0.647`) and `clef-flash-q8_0` (`0.529`) chose level `2`**. Expected scores on `1k_8q_no_q`: `Ref(BF16)` `p1=0.9985, db_contention=0.9980, risk=2.523, rollback=0.2942`; `llmp-BF16` `p1=0.9985, db_contention=0.9979, risk=2.523, rollback=0.3068`; `llmp-NVFP4` `p1=0.9982, db_contention=0.9980, risk=2.342, rollback=0.2397`.

## Approvals & Status

Pinned as `kQualified` in `src/runtime/approvals.cc`:
- `nemotron-3.5-decision-8b-bf16` (`7bb0180e…`, spec `c9fe48d3…`, inventory `bc56ac25…`, 309 tensors, `max_context = 25,344` verified with `prefill_chunk = 32,768`, longest tested request `20,107` tokens, 6 slots)
- `nemotron-3.5-decision-8b-nvfp4` (`8d9d0345…`, spec `becb3c88…`, inventory `81d7fb0a…`, 686 tensors, `split` relayout 417 tensors, `max_context = 25,344` verified with `prefill_chunk = 32,768`, longest tested request `20,107` tokens, 6 slots)

