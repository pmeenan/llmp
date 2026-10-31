<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Kimi-Linear, GLM-4.7-Flash (`deepseek2`), and Mistral Small 4 (`mistral4`) Declarative Architecture Mappings

This experiment report documents the design, implementation, and empirical verification of declarative architecture mappings and required component capability extensions for the three MLA/KDA covering-set models in [docs/m35-families.md](file:///home/pmeenan/src/llmp/docs/m35-families.md):
1. **Kimi-Linear-48B-A3B-Instruct** (`kimi-linear`, `bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF@228dbe476e5a02091624a19068f4c962caa8a1c5`)
2. **GLM-4.7-Flash** (`deepseek2`, `unsloth/GLM-4.7-Flash-GGUF@0d32489ecb9db6d2a4fc93bd27ef01519f95474d`)
3. **Mistral Small 4 119B-2603** (`mistral4`, `unsloth/Mistral-Small-4-119B-2603-GGUF@bd93c721735aa32c035c0f19e738cb3371fd56ff` and `turboderp/Mistral-Small-4-119B-2603-exl3@0c2fc726b6be9359236c75eed71eda97ddc2a156`)

## Prospective Protocol Reference

- **Protocol Path:** `/tmp/protocol-m35-kimi-linear-and-glm-mla-mappings.md`
- **Protocol SHA-256:** `8554f06329bc6787b4b9f1e8da99743322c3885906aec63c5a46efac41f19929`

## Component Extensions

### 1. `attention.kda` (`src/components/kda.cc`)
- Updated role `kA` (`"a"`) in `kRoles` with:
  ```cpp
  WeightRole{.name = "a",
             .encodings = kNormEncodings,
             .derived = kLogDecay,
             .import_transform = {.squeeze_rank = 2, .squeeze_axes = 0b001}},
  ```
- In GGUF (`bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF`), `blk.{layer}.ssm_a` is stored as rank 2 with shape `[1, heads]` (`ne[0] = 1, ne[1] = heads`). The import transform declared on the role drops axis 0, squeezing the tensor into 1D `[heads]`.

### 2. `attention.mla` (`src/components/mla.cc`)
- Extended parameters in `kParams`:
  - `Flag("split_kv_b")` (optional boolean, fallback 0.0)
  - `Flag("nope")` (optional boolean, fallback 0.0)
  - `rope_factor` (`kReal`, optional, least 1.0, most 1e6, fallback 1.0)
  - `yarn_context` (`kInt`, optional, least 0, most 1048576, fallback 0.0)
  - `beta_fast` (`kReal`, optional, least 0.0, most 1e6, fallback 32.0)
  - `beta_slow` (`kReal`, optional, least 0.0, most 1e6, fallback 1.0)
  - `yarn_log_multiplier` (`kReal`, optional, least 0.0, most 10.0, fallback 0.0)
- Added weight roles `kKB = "k_b"` and `kVB = "v_b"` to `kRoles`.
- When `split_kv_b == true`:
  - `Shapes`: Requires `kKB` `{qk_nope_dim, kv_lora_rank, heads}` and `kVB` `{kv_lora_rank, v_dim, heads}` instead of `kKvB`.
  - `State`: Returns 1-head latent KV cache (`kv_heads = 1`): `k` cell has width `kv_lora_rank + qk_rope_dim`, `v` cell has width `kv_lora_rank`.
  - `Emit` & `Reference`:
    - Absorbs $k_b$ into $q_{nope}$ via `b.MatMul(w(kKB), q_nope_3d)` to produce `{kv_lora_rank, rows, heads, 1}`.
    - When `qk_rope_dim > 0`: applies RoPE if `!nope` (including YaRN scaling when `rope_factor > 1.0F`), or skips RoPE if `nope == true`.
    - Stores $k_{lat} = [c_{norm}, k_r]$ and $v_{lat} = c_{norm}$ into the 1-head latent KV cache.
    - Attends with `kv_heads = 1`, `kd = kv_lora_rank + qk_rope_dim`, `vd = kv_lora_rank`, `scale = 1.0F / std::sqrt(static_cast<float>(qk_dim))`.
    - Multiplies the joined attention output `{kv_lora_rank, rows, heads}` by `w(kVB)` (`{kv_lora_rank, v_dim, heads}`) to produce `{v_dim * heads, rows}`, and projects with `w(kOutput)`.

## Declarative Mapping Extensions

### 1. `ParamRule` Dimension Extraction (`FromTensorDim`)
- `src/spec/mapping.h`: Added `std::int32_t tensor_axis = -1;` to `struct ParamRule`.
- `src/spec/mappings/rules.h`:
  - Added `tensor_axis` to `struct ParamEdit` and `Edited()`.
  - Added `FromTensorDim(slot, param, tensor, axis = -1, layer_types = {})`:
    ```cpp
    constexpr ParamRule FromTensorDim(std::string_view slot, std::string_view param,
                                      std::string_view tensor, std::int32_t axis = -1,
                                      std::string_view layer_types = {}) {
      return {.slot = slot,
              .param = param,
              .layer_types = layer_types,
              .tensor = tensor,
              .tensor_axis = axis,
              .type = ValueType::kInt,
              .optional = true};
    }
    ```
- `src/spec/mapping.cc`: Updated expression construction for `ExprKind::kTensorDim` to pass `.fixed_index = r.tensor_axis`.

### 2. Declarative Mappings (`src/spec/mappings/mla.{h,cc}`)
- **`KimiLinearMapping()` (`kimi-linear`):**
  - Architecture: `"kimi-linear"`, container `"gguf"`.
  - Layer type selection via `attention.head_count_kv` array mapping 0 $\to$ `'k'` (`attention.kda`) and 1 $\to$ `'m'` (`attention.mla`).
  - Layer count 27, with layer 0 dense SwiGLU (`leading_dense_block_count = 1`) and layers 1..26 routed + shared sigmoid MoE (`ffn.moe`, 256 experts top-8 + 1 shared expert, `router_bias = true`).
  - GGUF parameter extraction: reads `f_rank` and `g_rank` from `blk.0.ssm_f_a.weight` and `blk.0.ssm_g_a.weight` via `FromTensorDim`.
- **`DeepSeek2Mapping()` (`deepseek2`):**
  - Architecture: `"deepseek2"`, container `"gguf"`.
  - Layer count 47, with layer 0 dense SwiGLU (`leading_dense_block_count = 1`) and layers 1..46 routed + shared sigmoid MoE (`ffn.moe`, 64 experts top-4 + 1 shared expert, `router_bias = true`).
  - MLA parameters: reads `qk_nope_dim = 192` from `blk.0.attn_k_b.weight` and `v_dim = 256` from `blk.0.attn_v_b.weight` via `FromTensorDim`.
- **`Mistral4Mapping()` (`mistral4`):**
  - Architecture: `"mistral4"`, `source_architectures = {"mistral3"}`, containers `{"gguf", "safetensors"}`.
  - 36 layers of MLA with q-LoRA (`q_lora_rank = 1024`, `kv_lora_rank = 256`, `qk_nope_dim = 64`, `qk_rope_dim = 64`, `v_dim = 128`, 32 heads, YaRN $\times 128$ over 8,192 with `yarn_log_multiplier = 0.1`).
  - Softmax MoE (`ffn.moe`, 128 experts top-4 + 1 shared expert) with `stacked = true` in GGUF (`ffn_gate_up_exps.weight`) and `stacked = false` in safetensors/EXL3.

## Empirical Verification

1. **`tests/unit/components_test.cc`:**
   - `ComponentsTest.MlaSplitKvBMatchesReference`: Verified `split_kv_b = true` with decoupled RoPE agrees with scalar reference within $10^{-4}$.
   - `ComponentsTest.MlaSplitKvBNoPeMatchesReference`: Verified `split_kv_b = true` with `nope = true` agrees with scalar reference within $10^{-4}$.
   - `ComponentsTest.MlaAbsorbedSplitKvBMatchesUnabsorbed`: Verified exact mathematical equivalence between absorbed $k_b/v_b$ and unabsorbed $W_{kv\_b} = [W_{k\_b}^T ; W_{v\_b}]$ within FP16 quantization noise ($10^{-3}$).
   - `ComponentsTest.KdaSsmAImportTransformSqueezes2DTo1D`: Verified `attention.kda` role `a` declares `.squeeze_rank = 2, .squeeze_axes = 0b001`.
   - `ComponentCatalogTest.ImportTransformsAreConsistentWithTheirComponents`: Verified catalog consistency across all 8 squeezed roles.

2. **`tests/unit/spec_test.cc`:**
   - `MappingTest.CompiledMappingsAreValid`: All compiled declarative mappings validate successfully.
   - `MappingTest.SynthesizeAndValidateKimiLinearDeepSeek2AndMistral4`:
     - Synthesized and validated 3-layer `kimi-linear` (KDA + dense FFN on layers 0..1, MLA + MoE FFN on layer 2).
     - Synthesized and validated 2-layer `deepseek2` (MLA + dense FFN on layer 0, MLA + MoE FFN on layer 1).
     - Synthesized and validated 1-layer `mistral4` with YaRN RoPE and stacked MoE.
     - Automatically normalizes and validates real GGUF checkpoint headers if `/mnt/llm` is mounted.

3. **Hygiene & Boundary Checks:**
   - `python3 tools/llmp_headers.py`: Passed with 0 errors.
   - `python3 tools/llmp_boundaries.py`: Passed (778 files, 0 problems).
   - `git diff --check`: Clean (no trailing whitespace or conflict markers).
