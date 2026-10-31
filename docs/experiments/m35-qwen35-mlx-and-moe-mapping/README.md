<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Spike 42: M3.5 Qwen3.5 Dense & MoE MLX Mapping (`m35-qwen35-mlx-and-moe-mapping`)

## 1. Prospective Protocol & Context

- **Prospective Protocol:** `/tmp/protocol-m35-qwen35-mlx-and-moe-mapping.md`
- **Protocol SHA-256:** `c684a3cb5c7c07aad43bdba1bdd215b48412cb083452b84e612476017b6582fe`

This spike implements the M3.5 plan item for MLX affine and `SwitchGLU` MoE import mapping for Qwen3.5 dense and MoE models (`docs/plan.md` lines 2003–2007; Spike 42; `docs/decisions.md` D-085, D-107).

## 2. Changes Implemented

### 2.1 Architecture Admission & SwitchGLU Tensor Aliases (`src/spec/mappings/qwen35.cc`)
- **Expanded Source Architectures:**
  Expanded `kQwen35SourceArchitectures` from `{"qwen3_5", "qwen3_5_text"}` to:
  ```cpp
  constexpr std::array<std::string_view, 5> kQwen35SourceArchitectures{
      "qwen35moe", "qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"};
  ```
  This admits GGUF `general.architecture = "qwen35moe"` as well as HuggingFace / MLX `model_type = "qwen3_5_moe"` and `text_config.model_type = "qwen3_5_moe_text"`.
- **SwitchGLU Expert Projections:**
  Added `names::kFfnGateExpsSwitch`, `names::kFfnUpExpsSwitch`, and `names::kFfnDownExpsSwitch` to `kQwen35TensorAliases` so `mlx-lm`'s 3D stacked expert arrays:
  - `(language_model.)model.layers.{layer}.mlp.switch_mlp.gate_proj.{weight,scales,biases}`
  - `(language_model.)model.layers.{layer}.mlp.switch_mlp.up_proj.{weight,scales,biases}`
  - `(language_model.)model.layers.{layer}.mlp.switch_mlp.down_proj.{weight,scales,biases}`
  map to `blk.{layer}.ffn_{gate,up,down}_exps.{weight,weight_scale,weight_bias}` with `.experts = true` and `.any_part = true`.
- **Auxiliary MTP Drafter Exclusion:**
  Added `"mtp."` and `"language_model.mtp."` to `kQwen35IgnoredPrefixes` so checkpoints carrying auxiliary MTP drafter weights alongside a target Qwen3.5 stage exclude them cleanly during target import.
- **MLX Fold Semantics:**
  Maintained `kQwen35Folds`:
  - `FoldRule{.fold = "norm.plus_one", .container = "mlx"}` (`.imported = false`) because `mlx-lm` converts zero-centered RMSNorm weights into scale weights with `+1.0` already baked in. `Normalize` includes `"norm.plus_one"` in the stage's effective folds without adding `+1.0` a second time.
  - `FoldRule{.fold = "ssm.a_neg_exp", .container = "mlx", .imported = true}` applied by `FoldDerivedParameters` to convert BF16 `A_log` to F32 `-exp(A_log)`.
  - `FoldRule{.fold = "gdn.value_heads_tiled", .container = "mlx", .imported = true}` applied by `OrderHeads` across all affine split parts of GDN projections.

### 2.2 Comprehensive Unit Tests (`tests/unit/import_mlx_normalize_test.cc`)
- Added `ImportMlxNormalizeTest.Qwen35DenseAndMoeMlxSynthesizeAndValidateSplitParts`:
  - Builds synthetic `mlx` sources for `"qwen3_5"` (dense FFN with split parts `kCodes`, `kBlockScales`, `kBiases`) and `"qwen3_5_moe"` (MoE with 3D affine expert tensors, 8-bit affine router and shared-expert gate, 4-bit affine shared-expert projections).
  - Validates `spec::ResolveSourceMapping(spec::mappings::Qwen35Mapping(), ...)`, `spec::Synthesize`, and `components::ValidateSpec`.
  - Asserts that all 3 affine parts (`kCodes`, `kBlockScales`, `kBiases`) are bound for `gate_experts`, `up_experts`, and `down_experts`.
- Added `ImportMlxNormalizeTest.RealStagedQwen35DenseAndMoeMlxCheckpointsNormalizeAndValidate`:
  - Inspects `/mnt/llm/checkpoints/hf/TensorFold/Qwen3.8-27B-MLX-4bit@70ae7fac63274ff2eac54152031433374cb80f2f` and `/mnt/llm/checkpoints/hf/TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP@81169a9bc511a27c1b4eedb77a2cd98ced431847`.
  - Exercises `ReadCheckpoint`, `NormalizationBound`, `Normalize`, `components::ValidateSpec`, and `components::StageLayout(plan->spec(), 0, 8192, 512)`.
  - Asserts `plan->planned_folds()` has 2 planned imported folds (`gdn.value_heads_tiled` and `ssm.a_neg_exp`), preventing double-application of `norm.plus_one`, while `plan->spec().stages[0].folds` contains all three (`gdn.value_heads_tiled`, `norm.plus_one`, `ssm.a_neg_exp`).

## 3. Verification

- `spec_test` passes: 42/42 tests pass cleanly.
- `import_mlx_normalize_test` passes including both Qwen3.5 synthetic and staged checkpoint tests.
- Static checks `python3 tools/llmp_headers.py` and `python3 tools/llmp_boundaries.py` pass cleanly.
