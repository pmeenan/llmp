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

