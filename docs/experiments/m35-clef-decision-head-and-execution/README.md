<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Clef Joint Schema Decision Head, Record Encoding, Safetensors Loader, and Batched Execution Report

- **Prospective Protocol:** `/tmp/protocol-m35-clef-decision-head-and-execution.md`
- **Protocol SHA-256:** `c5bc007504051b1691db95869c1d55fa8dacd6f3b85a2c8a819be7983d05a0f5`
- **Target Worktree:** `/home/pmeenan/src/llmp-u7a-hc-post`
- **Archived Checkpoints:**
  - `Cloudflare/clef@2f3de3dd85f379784083b0814d997ab627200f0c` (`hidden_size: 5120`)
  - `Cloudflare/clef-flash@17f0b0ad64efb65d273590632833508766b2aae6` (`hidden_size: 4096`)
  - `Cloudflare/clef-omni@0db1cd2607d76a7bdb2a382f659e7b313079f84b` (`hidden_size: 2048`)

## 1. Overview & Architectural Role

Clef (SystemOne) extends multimodal Qwen language backbones with a typed joint schema decision head (`joint_schema_model.py`):
1. **Backbone Execution:** Contextual hidden states are produced by the multimodal backbone (`hidden_states`).
2. **Joint Schema Decisions:** Rather than sampling autoregressive text, a specialized joint schema head computes conditioned logits and softmax probabilities across all schema questions and allowable options in a single forward pass.
3. **Question Types:** Supports `noul` (boolean/yes-no decisions), `choice` (categorical options), and `score` (ordinal/scalar rating levels).
4. **Joint Evidence & Interaction:** Question and option representations cross-attend to full sequence memory via `EvidenceRoutingLayer`, route option summaries, and interact via a 4-layer `TransformerDecoderLayer` before scoring through combined lexical prior, joint cosine similarity, and 4-way feature residual scoring.

## 2. Checkpoint & Tensor Inventory

Inspection of the archived checkpoints on `/mnt/llm` confirms exact configurations across all 3 tiers:
- `clef`: `hidden_size = 5120, width = 1024, routing_layers = 2, layers = 4, heads = 16, feedforward = 4096`
- `clef-flash`: `hidden_size = 4096, width = 1024, routing_layers = 2, layers = 4, heads = 16, feedforward = 4096`
- `clef-omni`: `hidden_size = 2048, width = 1024, routing_layers = 2, layers = 4, heads = 16, feedforward = 4096`

Each `joint_head.safetensors` contains exactly **122 tensors**:
- **Backbone Normalization & Global Projections (9 tensors):**
  - `hidden_norm.weight` `[hidden_size]`, `hidden_norm.bias` `[hidden_size]`
  - `memory_projection.weight` `[width, hidden_size]`
  - `question_projection.weight` `[width, hidden_size]`
  - `option_question_projection.weight` `[width, hidden_size]`
  - `global_projection.weight` `[width, hidden_size]`
  - `option_context_projection.weight` `[width, hidden_size]`
  - `option_lexical_projection.weight` `[width, hidden_size]`
  - `type_embedding.weight` `[3, width]`
- **Evidence Routing Layers (2 layers $\times$ 14 tensors = 28 tensors):**
  - `evidence_layers.{l}.query_norm.{weight,bias}` `[width]`
  - `evidence_layers.{l}.memory_norm.{weight,bias}` `[width]`
  - `evidence_layers.{l}.attention.in_proj_weight` `[3*width, width]`, `in_proj_bias` `[3*width]`
  - `evidence_layers.{l}.attention.out_proj.weight` `[width, width]`, `out_proj_bias` `[width]`
  - `evidence_layers.{l}.feedforward_norm.{weight,bias}` `[width]`
  - `evidence_layers.{l}.feedforward.0.weight` `[feedforward, width]`, `bias` `[feedforward]`
  - `evidence_layers.{l}.feedforward.3.weight` `[width, feedforward]`, `bias` `[width]`
- **Option Summary Normalization (2 tensors):**
  - `option_summary_norm.weight` `[width]`, `option_summary_norm.bias` `[width]`
- **Joint Transformer Decoder (4 layers $\times$ 18 tensors = 72 tensors):**
  - `layers.{l}.norm1.{weight,bias}` `[width]`
  - `layers.{l}.self_attn.in_proj_weight` `[3*width, width]`, `in_proj_bias` `[3*width]`
  - `layers.{l}.self_attn.out_proj.weight` `[width, width]`, `out_proj_bias` `[width]`
  - `layers.{l}.norm2.{weight,bias}` `[width]`
  - `layers.{l}.multihead_attn.in_proj_weight` `[3*width, width]`, `in_proj_bias` `[3*width]`
  - `layers.{l}.multihead_attn.out_proj.weight` `[width, width]`, `out_proj_bias` `[width]`
  - `layers.{l}.norm3.{weight,bias}` `[width]`
  - `layers.{l}.linear1.weight` `[feedforward, width]`, `bias` `[feedforward]`
  - `layers.{l}.linear2.weight` `[width, feedforward]`, `bias` `[width]`
- **Field & Option Output Normalization and Residual Scorer (11 tensors):**
  - `field_norm.{weight,bias}` `[width]`
  - `option_norm.{weight,bias}` `[width]`
  - `residual_scorer.0.weight` `[width, 4*width]`, `bias` `[width]`
  - `residual_scorer.3.weight` `[1, width]`, `bias` `[1]`
  - `prior_logit_scale` `[]`
  - `joint_logit_scale` `[]`
  - `residual_gate` `[]`

Total: $9 + 28 + 2 + 72 + 11 = 122$ tensors.

## 3. Implementation Details

- **`src/model/clef_pipeline.h` / `clef_pipeline.cc`:**
  - `BuildClefNoulOptions`, `BuildClefChoiceOptions`, `BuildClefScoreOptions`: exact criteria formatting matching `question_options` in `joint_schema_model.py`.
  - `EncodeClefRecord`: tokenizes and formats prompt structure (`<|im_start|>system...`, `STATE:`, `SCHEMA FIELDS:`, `FIELD k`, `INSTRUCTION:`, `ALLOWED OPTIONS:`, `OPTION j: {"description":"...","option_id":"..."}`, `END FIELD`, `JOINT SCHEMA DECISIONS:`), tracks precise token spans for questions and options, shifts spans by `prefix + state` offset, and respects `max_state_tokens` and `max_length`.
  - `ParseClefHeadConfig`: parses `joint_head_config.json`.
  - `InspectClefJointHeadSafetensors`: parses the 8-byte length safetensors header and verifies all 122 tensors and tensor dimensions.
  - `LoadClefJointHeadSafetensors`: decodes `BF16` / `F16` / `F32` tensors directly into `ClefJointHeadWeights`.
  - `EvaluateClefJointHead`: executes the full forward computation:
    - LayerNorm on hidden states, memory projection, global vector extraction.
    - Question mean pooling and option context/lexical pooling.
    - Multihead cross-attention evidence routing over memory.
    - Scaled dot-product option summary routing and normalization.
    - 4-layer transformer decoder with `norm_first=True`.
    - Cosine similarity + 4x feature residual scoring gated by `sigmoid(residual_gate)`.
    - Logit scale clamping to $\ln(100.0) \approx 4.60517$.
    - Softmax per-question probabilities.
  - `EvaluateClefJointHeadBatch`: executes ragged batches, producing bit-identical results to solo evaluations.

## 4. Verification

- `tests/unit/clef_pipeline_test.cc`:
  - `BuildClefOptionsCoversAllQuestionTypes`: verifies option building across Noul, Choice, and Score.
  - `EncodeClefRecordConstructsExactPromptAndShiftedSpans`: verifies prompt encoding, media placeholder tokens, and token span monotonicity.
  - `EncodeClefRecordHonorsMaxStateTokensAndMaxLength`: verifies state truncation and length bounds error checks.
  - `ParseClefHeadConfigParsesValidAndRejectsInvalid`: verifies configuration parsing and validation.
  - `InspectRealCheckpointsIfAvailable`: verifies all 3 real checkpoints (`clef`, `clef-flash`, `clef-omni`) on `/mnt/llm` against expected tensor shapes and checks mismatch rejection.
  - `EvaluateClefJointHeadSoloVsRaggedBatchBitEquivalence`: verifies probability normalization ($\sum p_i = 1.0$) and bit-identical output between solo and batched execution.
  - `RealCheckpointLoadAndEvaluationIfAvailable`: loads `clef-flash` real weights and executes a forward pass with verified finite probabilities.
- Audit checks:
  - `python3 tools/llmp_headers.py`: PASSED (0 problems)
  - `python3 tools/llmp_boundaries.py`: PASSED (778 files, 0 problems)
  - `git diff --check`: PASSED (clean)
