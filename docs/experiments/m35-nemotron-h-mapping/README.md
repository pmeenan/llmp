<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Nemotron-H Hybrid Mamba2 + Attention + MoE Mapping Report

- **Prospective Protocol:** `/tmp/protocol-m35-nemotron-h-mapping.md`
- **Protocol SHA-256:** `7934e60bdb241992433fa091274a804409742705cd4dafd7447c55935f33d7e9`
- **Target Worktree:** `/home/pmeenan/src/llmp-u7a-hc-post`
- **Remote Host:** `spark-b` (NVIDIA DGX Spark, GB10, aarch64)

## 1. Summary of Changes

This spike implements the declarative `nemotron_h` architecture mapping supporting NVIDIA Nemotron 3.5 Lightning (`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit`), Nemotron 3.5 Bolt, and Nemotron 3 Super across GGUF, safetensors, and MLX containers:

1. **Declarative Mapping (`src/spec/mappings/nemotron_h.h` & `src/spec/mappings/nemotron_h.cc`):**
   - Canonical architecture `nemotron_h`, source architectures `{"nemotron_h_moe", "nemotron_h_text"}`, supported containers `{"gguf", "safetensors", "mlx"}`.
   - 52-layer Nemotron 3.5 Lightning schedule (`"mememamemememamemememamemememamemememamemememamememe"`: 23 Mamba2, 23 MoE, 6 Attention layers) with `layer_type_key = "layer_types"`.
   - `kNemotronHLayerTypeCodes` mapping:
     - 0: `'m'` (`"mamba"` -> `attention.mamba2`)
     - 1: `'a'` (`"attention"` -> `attention.dense` with NoPE)
     - 2: `'e'` (`"moe"` -> `ffn.moe` with ungated squared-ReLU and `sigmoid_topk` routing)
     - 3: `'d'` (`"mlp"` -> `ffn.glu` with ungated squared-ReLU)
   - Parameter and fold rules:
     - `ssm.a_neg_exp` fold for GGUF, safetensors, and MLX.
     - Attention with `rotation = "none"`, `rope_dims = 0`, `qk_norm = false`, `output_gate = false`, `scale_scores = true`.
     - MoE with `activation = "relu2"`, `ungated = true`, `router = "sigmoid_topk"`, `router_bias = true`, optional `latent_dim`.
   - Complete metadata classification for Nemotron HF / MLX configs:
     - Aliases for all block counts, dimensions, activation names, Mamba2 hyperparameters, and MoE routing fields.
     - Auxiliary namespaces for training/generation options (`chunk_size`, `expand`, `hidden_dropout`, `moe_shared_expert_overlap`, `mtp_layers_block_type`, `num_logits_to_keep`, `num_nextn_predict_layers`, `pad_token_id`, `partial_rotary_factor`, `rescale_prenorm_residual`, `residual_in_fp32`, `rope_theta`, `time_step_floor`, `time_step_max`, `time_step_min`, `use_mamba_kernels`).
     - Null semantics for `"moe_latent_size"` and `"sliding_window"`.

2. **NoPE Rotation Support (`src/components/attention.cc`):**
   - Added `"none"` to `kRotations` (`{"neox", "normal", "none"}`), allowing declarative mappings to configure attention layers without position embeddings (`rope_dims = 0`).

3. **Dynamic Layer Type Codes (`src/spec/mapping.cc`):**
   - Updated mapping validation (`HasLayerType`, `TypesWithin`) to recognize custom layer type codes registered in `mapping.layer_type_codes`.

4. **Unit Tests:**
   - `tests/unit/spec_test.cc`: added `MappingTest.SynthesizeNemotronHWithMambaAttentionAndMoeLayers` synthesizing a 3-layer Nemotron-H model containing `'m'`, `'a'`, and `'e'` layers and validating the spec against the component catalog.
   - `tests/unit/import_mlx_normalize_test.cc`: added `ImportMlxNormalizeModelsTest.RealStagedNemotronLightningNormalizesCleanly` reading the real staged 4-bit MLX checkpoint (`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit@8bbcb5b6a46a4409d47832b6fdc2fcc9183c83e8`) and verifying that all 52 layers (23 Mamba2, 23 MoE, 6 Attention) and all 729 tensors normalize cleanly.

## 2. Verification

### Native (x86_64 Linux Workstation)
- Built target test suites under `hostlock`.
- Ran unit tests:
  - `MappingTest.SynthesizeNemotronHWithMambaAttentionAndMoeLayers`: PASSED (0 ms)
  - `ImportMlxNormalizeModelsTest.RealStagedNemotronLightningNormalizesCleanly`: PASSED (250 ms)
  - `ctest -R unit.MappingTest -LE models`: 100% passed (33/33 tests passed, 1.65s)
  - `ctest -R unit.ImportMlxNormalizeTest`: 100% passed (8/8 tests passed, 1.86s)
  - `ctest -R unit.ImportNormalizeTest -LE models`: 100% passed (35/35 tests passed, 1.81s)
- Hygiene & boundary checks:
  - `python3 tools/llmp_headers.py`: PASSED (0 problems)
  - `python3 tools/llmp_boundaries.py`: PASSED (774 files, 0 problems)
  - `git diff --check`: PASSED (clean, 0 whitespace errors)

### Remote (`spark-b`, GB10 aarch64)
- Synced worktree to `spark-b:~/llmp/` via `rsync -avz --delete --exclude 'build' --exclude '.git'`.
- Built target test suites with `spark-job start --shared --name build-nemotron-h -C /home/pmeenan/llmp -- ./tools/build test spark-native --target spec_test import_mlx_normalize_test import_normalize_test`.
- Executed and verified tests on `spark-b`:
  - `MappingTest.SynthesizeNemotronHWithMambaAttentionAndMoeLayers`: PASSED (0.01s)
  - `ImportMlxNormalizeModelsTest.RealStagedNemotronLightningNormalizesCleanly`: PASSED (0.23s)
- Verified compute status: `~/.local/bin/spark-job busy`: 0 GPU processes, `spark-56f5: free`.
