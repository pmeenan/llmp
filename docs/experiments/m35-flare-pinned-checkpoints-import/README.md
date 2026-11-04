<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Spike 54: M3.5 Flare Pinned Checkpoints Import, Inspection & Qualification (`m35-flare-pinned-checkpoints-import`)

> **Superseded in part (slice 0c, 2026-11-03).** The `conv.dynamic`, `head.lilicorr` and DFlash2
> candidate-selector components, the DFlash2 and LiLiCorr mappings and
> `src/model/drafter_pipeline.{h,cc}` described below were removed: their formulas are not
> upstream's (vLLM `qwen3_dflash2.py`, `lilicorr.py`), and nothing here was compared with an
> independent reference. What remains valid is the header and configuration inspection of the
> archived checkpoints. EAGLE-3 is now a drafter-role mapping that composes onto a target
> ([model-support](../../model-support.md#drafter-pipeline-families)).


**Author:** llmpalooza contributors  
**Date:** 2026-10-31  
**Status:** Complete  
**Governing Decisions:** D-107, D-108, D-109, D-114, D-121  

---

## 1. Executive Summary & Objectives

This spike qualifies Flare `e7b8c01`'s pinned same-checkpoint comparator packages on `/mnt/llm/checkpoints/hf/` (`docs/plan.md` lines 1376–1402; `docs/flare-assessment.md`):

1. **One-Spark M3.5 Flare Comparator Checkpoints:**
   - `local-inference-lab/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD@dc5b8ab2fa14bc4fecd6886273b7ebc6095662e2`:
     `model_type = qwen4_exp`, 21 shards under `tensors/`, 375,487 tensors combining NVFP4 + CSF scales (`csf_32x2_v1`), MXFP8 linears, and FP8 indexers.
   - `nvidia/Qwen3.8-27B-NVFP4@482ca0f3832238542f8f5295dde86b5f22711d80`:
     `model_type = qwen3_5`, 3 shards, 2,194 tensors with ModelOpt NVFP4 (`weight`, `weight_scale`, `weight_scale_2`, `input_scale`). All 193 NVFP4 layers paired with `kCodes`, `kBlockScales`, and `kTensorScale`.
   - `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB@c6cc2e8ffa353403213d6b9b18aaf8eb684d705a`:
     `model_type = nemotron_h_omni`, `llm_config.model_type = nemotron_h_puzzle`, 88 hybrid Mamba2 / LatentMoE / Attention layers (40 Mamba2, 40 LatentMoE, 8 Attention), variable per-layer MoE `block_configs` (`moe_intermediate_size` in `{1536, 2048, 2304, 2560}`, `n_routed_experts` in `{240, 304, 368, 432, 496}`, `num_experts_per_tok = 9`, `moe_latent_size = 1024`), 90 shards, 28,885 tensors with NVFP4 + FP8 mixed precision.
   - `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr@abd478065678ee83a93821c4b3f512da24e4cecb`:
     `model_type = qwen3`, `architectures = ["LiLiCorrDraftModel"]`, 5 sliding-attention layers (`sliding_window = 1024`, `attention_sink_bias = true`), `dflash_config` with `projector_type = "lilicorr"`, `target_layer_ids = [1, 18, 35, 51, 68, 85]`, `lilicorr_enabled = true`, `conv_kernel_size = 2`, `conv_group_size = 16`, dynamic depthwise conv projections, and NVFP4 MLP projections (179 tensors).

2. **Two-Spark M4 Flare Comparators (Inspected on `/mnt/llm`):**
   - `local-inference-lab/GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD@dec48abd33efa73c3bb7c95b74eee10cad34f9be`
   - `local-inference-lab/DeepSeek-V4-Flash-Vision-Exp-lossless-CSF@45fd997626821b131a904b1ae2304bb673c9458d`

---

## 2. Implementation Details

### 2.1 ModelOpt Quantization Reader Enhancements (`src/import/readers/hf_quant.cc`)

1. **`modelopt_fp4` Method Recognition:**
   Updated `Normalize(json::Value object)` to accept both `quant_method == "modelopt"` and `quant_method == "modelopt_fp4"`.
2. **Selective Multi-Part Layer Schemes:**
   In `ModelOpt` mixed-precision parsing, only layers with block-scaled algorithms (`NVFP4`, `W4A16_NVFP4`, `MXFP8`, `MXFP4`, etc.) are mapped into `q.layers`. Layers quantized with other schemes (such as GGML-packed `IQ2_XXS` and `Q8_0` in Bolt-74B, or scalar `FP8` in Qwen3.8-27B) are left unmapped rather than aborting checkpoint loading.
3. **Scalar Scale Detection:**
   In `ApplyQuantization`, scale companion matching checks `!weight || (!is_csf && Elements(tensors[i]) <= 1)`. Tensors with $\le 1$ element (scalar scales such as `linear_attn.*.weight_scale` in ModelOpt FP8) are recognized as dense scalar parameters rather than block scale grids.
4. **Compatible Pattern vs. Expanded Exclusion Matching:**
   In `RecognizeQuantization`, when `config.json` specifies wildcard patterns (`*attention_conv*`) while `hf_quant_config.json` provides the resolved per-module list, the configurations are recognized as compatible, resolving to `from_hf`'s explicit exclusion list.

### 2.2 LiLiCorr Drafter Support & Dynamic 1D Convolution (`tests/support/`)

1. **`DrafterFamilyKind::kDFlashLiLiCorr`:**
   Added `kDFlashLiLiCorr` and extended `DrafterConfigInfo` with `lilicorr_enabled`, `lilicorr_candidate_topk`, `lilicorr_hidden_size`, `lilicorr_num_layers`, `lilicorr_num_heads`, `lilicorr_mlp_ratio`, `lilicorr_factor_dim`, `lilicorr_vector_eps`, `lilicorr_logit_scale`, and `attention_sink_bias`.
2. **LiLiCorr Dynamic Depthwise 1D Convolution (`ExecuteLiLiCorrDynamicConv1d`):**
   Implemented causal temporal convolution ($K=2$) over token sequences $[T, H]$ using `base_kernel` $[2, 2, H]$ modulated by low-rank linear projection $W_{proj}$ $[R, H]$ ($R = 1024, H = 4096$):
   $$\Delta_t = W_{proj} \cdot x_t$$
   $$K_t[k, c] = \text{base\_kernel}[k, 0, c] + \text{base\_kernel}[k, 1, c] \cdot \Delta_t[c \pmod R]$$
   $$y_t[c] = \sum_{k=0}^{K-1} K_t[k, c] \cdot x_{t-k}[c]$$
3. **Nemotron-Bolt Puzzle Inspector (`InspectNemotronBoltPuzzleConfig` & `InspectNemotronBoltDirectory`):**
   Parsed `nemotron_h_omni` and `nemotron_h_puzzle` configurations, extracting the 88-layer hybrid sequence (40 Mamba2, 40 LatentMoE, 8 Attention), `moe_latent_size = 1024`, `moe_shared_expert_intermediate_size = 5376`, and heterogeneous per-layer MoE `block_configs`.

---

## 3. Verification & Qualification Results

### 3.1 Unit Tests

- `tests/unit/drafter_pipeline_test.cc`:
  All 13 tests passed, including:
  - `InspectSyntheticLiLiCorrConfig`: Validated extraction of all LiLiCorr parameters.
  - `ExecuteLiLiCorrDynamicConv1dExactEvaluation`: Validated causal temporal convolution with exact mathematical trace.
  - `InspectNemotronBoltPuzzleConfig`: Validated synthetic hybrid puzzle configuration.
  - `InspectLiveNemotronBoltCheckpoint`: Validated live 88-layer checkpoint on `/mnt/llm`.
  - `InspectAllArchivedDrafterCheckpointsOnMntLlm`: Verified all 16 drafter checkpoints on `/mnt/llm` including LiLiCorr.
- `tests/unit/import_models_test.cc`:
  `ImportSafetensorsModelsTest.FlareComparatorCheckpointsReadCleanly` passed across all 4 Flare comparator checkpoints and 2 M4 comparator checkpoints:
  - `Qwen3.8-27B-NVFP4`: 3 shards, 2,194 tensors, 193 NVFP4 paired layers.
  - `Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD`: 21 shards under `tensors/`, 375,487 tensors, CSF and MXFP8 paired.
  - `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB`: 90 shards, 28,885 tensors, 80 NVFP4 paired layers.
  - `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr`: 1 shard, 179 tensors, NVFP4 MLP linears paired.
  - `GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD`: Verified `glm5_next` architecture.
  - `DeepSeek-V4-Flash-Vision-Exp-lossless-CSF`: Verified config and index.

### 3.2 Linters and Boundary Checks

- `clang-format`: Formatted all modified files.
- `python3 tools/llmp_headers.py`: Passed with zero header violations.
- `python3 tools/llmp_boundaries.py`: Passed (`boundary check: 792 files, 0 problem(s)`).
