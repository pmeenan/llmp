<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Spike 50: EAGLE-3, DFlash / DFlash2, LiLi-Corr, Gemma 4 Assistant Centroids, and Muse-Glimmer Drafter Pipelines (`m35-drafters-eagle3-dflash2-and-mtp`)

> **Superseded in part (slice 0c, 2026-11-03).** The `conv.dynamic`, `head.lilicorr` and DFlash2
> candidate-selector components, the DFlash2 and LiLiCorr mappings and
> `src/model/drafter_pipeline.{h,cc}` described below were removed: their formulas are not
> upstream's (vLLM `qwen3_dflash2.py`, `lilicorr.py`), and nothing here was compared with an
> independent reference. What remains valid is the header and configuration inspection of the
> archived checkpoints. EAGLE-3 is now a drafter-role mapping that composes onto a target
> ([model-support](../../model-support.md#drafter-pipeline-families)).

## Executive Summary

This spike implements the M3.5 drafter family inspection, tensor verification, and mathematical reference operator pipelines in `tests/support/`, covering all 8 drafter family variants across 15 archived checkpoints on `/mnt/llm` (`docs/plan.md` lines 1966–2000, `docs/m35-families.md` lines 250–310).

## Drafter Family Variants

| Family (`DrafterFamilyKind`) | Representative Checkpoint | Architecture / Type | Key Projections & Weights |
| --- | --- | --- | --- |
| `kEagle3` | `nvidia/gpt-oss-120b-Eagle3-v3` | `LlamaForCausalLMEagle3` | `fc.weight` `[H, K*H]`, `input_norm`, `hidden_norm`, `2*H` QKV input width |
| `kEagle3` | `asherszhang/MiniMax-M2.7-EAGLE3-draft-vocab200k` | `LlamaForCausalLMEagle3` | `fc.weight` `[3072, 9216]`, `hidden_norm`, `6144` QKV input width |
| `kMistralEagle` | `mistralai/Mistral-Small-4-119B-2603-eagle` | `params.json` (Mistral) | `eagle_linear.weight` `[4096, 8192]`, MLA `wq_a`, `q_a_norm`, `kv_a_norm` |
| `kMistralEagle` | `mistralai/Mistral-Medium-3.5-128B-EAGLE` | `params.json` (Mistral) | `eagle_linear.weight` `[12288, 24576]`, standard GQA attention |
| `kCohereEagle` | `CohereLabs/North-Mini-Code-1.0-eagle` | `EagleCohereForCausalLM` | `model.fc.weight` `[2048, 4096]`, Cohere parallel block |
| `kGemma4Assistant` | `google/gemma-4-E2B-it-assistant` | `Gemma4AssistantForCausalLM` | `pre_projection` `[256, 3072]`, `post_projection` `[1536, 256]`, `centroids.weight` `[2048, 256]`, `token_ordering` `[262144]` |
| `kGemma4Assistant` | `google/gemma-4-E4B-it-assistant` | `Gemma4AssistantForCausalLM` | `pre_projection` `[256, 5120]`, `post_projection` `[2560, 256]`, `centroids.weight` `[2048, 256]`, `token_ordering` `[262144]` |
| `kGemma4Assistant` | `google/gemma-4-12B-it-assistant` | `Gemma4UnifiedAssistantForCausalLM` | `pre_projection` `[1024, 7680]`, `post_projection` `[3840, 1024]` |
| `kGemma4Assistant` | `google/gemma-4-26B-A4B-it-assistant` | `Gemma4AssistantForCausalLM` | `pre_projection` `[1024, 5632]`, `post_projection` `[2816, 1024]` |
| `kGemma4Assistant` | `google/gemma-4-31B-it-assistant` | `Gemma4AssistantForCausalLM` | `pre_projection` `[1024, 10752]`, `post_projection` `[5376, 1024]` |
| `kDFlash` | `ornith-ai/Ornith-1.5-35B-A3B-DFlash` | `DFlashDraftModel` | `fc.weight` `[2048, 16384]` (8 target layers), `hidden_norm.weight` |
| `kMuseGlimmerAssistant` | `meta-models/Muse-Glimmer-30B-assistant` | `MuseGlimmerAssistantModel` | `encoder.fc.weight` `[6656, 33280]` (5 target layers), `output_norm_enc.weight` |
| `kDFlashLaguna` | `poolside/Laguna-S-2.1-DFlash` | `DFlashLagunaForCausalLM` | `fc.weight` `[3072, 18432]` (6 target layers), `aux_hidden_norms.{0..5}.weight`, `hidden_norm.weight` |
| `kDFlash2` | `z-lab/Qwen3.8-27B-DFlash2` | `DFlash2DraftModel` | `fc.weight` `[5120, 25600]`, dynamic conv `attention_conv` & `mlp_conv`, `candidate_selector` (projection + codebooks) |
| `kDFlash2` | `incoai/GLM-5.3-Flash-DFlash2` | `DFlash2DraftModel` | `fc.weight` `[4096, 20480]`, dynamic conv, `candidate_selector` (rank 256, vocab 154,880) |

## Implemented Operator Pipeline

1. **EAGLE-3 Feature Fusion (`EvaluateEagle3FeatureFusion` & `ExecuteEagle3ConcatFc`):**
   - Combines $K$ auxiliary hidden states from the target model ($K \times H$).
   - If `norm_before_fc` is true, applies RMSNorm(`input_norm_weight`).
   - Projects via `fc_weight` $[H, K \times H]$ to produce `fc_out` of dimension $H$.
   - Applies RMSNorm(`hidden_norm_weight`) to `fc_out` and RMSNorm(`input_layernorm_weight`) to `token_embed`.
   - Concatenates $[norm\_embed; norm\_fc]$ into $2 \times H$ vector matching layer-0 attention input dimensions.

2. **DFlash / Laguna Context Projection (`ExecuteDFlashHiddenContextFc`):**
   - Normalizes each target slice with optional per-layer `aux_hidden_norms` (Laguna).
   - Projects via `fc_weight` $[H, K \times H]$ and applies `hidden_norm_weight`.

3. **DFlash2 Low-Rank Markov Candidate Selector (`EvaluateDFlash2CandidateSelector`):**
   - Projects query state $q = W_{proj} \cdot h \in \mathbb{R}^R$.
   - Accumulates previous token transition embedding: $q += \text{pred\_codebook}[prev\_token]$.
   - Computes Markov scoring dot products: $score[v] = q \cdot \text{succ\_codebook}[v]$ across $v \in [0, V-1]$.
   - Partially sorts and returns top-$k$ candidate token IDs and scores.

4. **Gemma 4 Masked Embedding Centroids (`LoadMaskedEmbeddingCentroids`, `LookupMaskedEmbeddingCentroid`, `EvaluateGemma4CentroidShortlist`):**
   - Reads 2048 BF16/FP16 centroids of dimension $H$ from `masked_embedding.centroids.weight`.
   - Reads 262,144-element token permutation `token_ordering` (cluster size = 128 tokens per centroid).
   - Computes query-centroid similarities and gathers candidate token shortlists.

5. **Multi-Token Prediction & Alignment (`ComputeMtpStageLogits`, `VerifyDrafterTargetAlignment`):**
   - Projects hidden states through RMSNorm and head weights to evaluate speculative stage logits.
   - Verifies target-drafter architectural compatibility (hidden dimensions, layer bounds, vocabulary subsets).

## Test Results

`tests/unit/drafter_pipeline_test` passed all 9 test suites:
- `DrafterPipelineTest.InspectSyntheticConfigsAllEightFamilies`: PASSED
- `DrafterPipelineTest.ExecuteEagle3ConcatFcAndFeatureFusion`: PASSED
- `DrafterPipelineTest.ExecuteDFlashHiddenContextFc`: PASSED
- `DrafterPipelineTest.EvaluateDFlash2CandidateSelector`: PASSED
- `DrafterPipelineTest.EvaluateGemma4CentroidsAndShortlist`: PASSED
- `DrafterPipelineTest.MapDrafterToTargetVocabAndMtpLogits`: PASSED
- `DrafterPipelineTest.VerifyDrafterTargetAlignment`: PASSED
- `DrafterPipelineTest.InspectAllArchivedDrafterCheckpointsOnMntLlm`: PASSED (verified `config.json` and safetensors headers across all 15 checkpoints on `/mnt/llm`)
- `DrafterPipelineTest.LoadMaskedEmbeddingCentroidsLiveCheckpoint`: PASSED (verified 2048 centroids and 262,144 permutation table on `gemma-4-E2B-it-assistant`)
