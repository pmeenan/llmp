<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Spike 45: Declarative Architecture Mappings for gpt-oss, MiMo-V2.6-Flash, Llama 4 Scout, and Muse Glimmer

## Protocol Provenance
- **Milestone:** M3.5 covering set architecture mapping completion
- **Prospective Protocol Path:** `/tmp/protocol-m35-gpt-oss-mimo-scout-muse-mappings.md`
- **Prospective Protocol SHA-256:** `87af6d7c2a84d4745edc3d908350aa27954b559f88195d1820175bbbb1d32a54`

## Summary & Objectives

Spike 45 implements the final four M3.5 covering-set architecture mappings and their required shared component capabilities:
1. **gpt-oss-120b** (`gpt-oss`, `gpt_oss`): 36 layers alternating sliding window-128 (`'s'`) and full attention (`'f'`); `attention.dense` with QKV and output biases, attention sinks, and YaRN scaling; `ffn.moe` with 128 experts (top-4), linear router bias with softmax routing, per-expert biases (`expert_bias = true`), and OpenAI SwiGLU activation (`swiglu_oai`).
2. **MiMo-V2.6-Flash-RL** (`mimo2`, `mimo_v2`): 48 layers with `hybrid_layer_pattern` (0 = full attention `'f'`, 1 = sliding window-128 `'s'` with sinks), `heads = 64`, `kv_heads = 4` on `'f'` and `8` on `'s'`, `key_dim = 192`, `value_dim = 128`, `value_scale = 0.707`, `rope_partial_factor = 0.334`; layer 0 dense FFN (`ffn.glu`, `hidden = 16384`), layers 1..47 MoE (`ffn.moe`, 256 experts, top-8, sigmoid router with router bias).
3. **Llama 4 Scout 17B-16E** (`llama4`, `llama4_text`): 48 layers repeating "sssg" (3 chunked window-8192 layers with `qk_norm_unweighted = true`, 1 full NoPE layer with `rope_dims = 0`); all 48 layers MoE with 16 routed experts (top-1) plus 1 shared expert (`hidden = 8192`), sigmoid router with `scale_expert_input = true`.
4. **Muse Glimmer 30B** (`muse-glimmer`, `muse_glimmer`): 52 layers repeating "sssg" (3 sliding window-2048 layers, 1 global NoPE layer); sandwich placement on both `attention.dense` and `ffn.glu`; `separate_output_gate = true` on attention (`blk.{layer}.attn_gate.weight`); `head.linear` with `scale = 0.1961161345243454` applied before `softcap = 20.0`.

## Component Extensions

1. **`src/components/attention.cc` (`attention.dense`):**
   - Added `Flag("separate_output_gate")` to `kCommonParams` (`kCommon = 40`).
   - Added weight role `kGate` (`"gate"`).
   - In `Shapes`: checks exclusivity between `output_gate` and `separate_output_gate`; requires `Role(kGate, {d.width, d.heads * d.vd})` when `separate_output_gate` is true.
   - In `Emit` and scalar `Reference`: projects normalized stream input with `w(kGate)` and multiplies attended outputs by `sigmoid(gate)` prior to `w(kOutput)`.
2. **`src/components/moe.{h,cc}` (`ffn.moe`):**
   - Added router bias support to `RouteKind::kSoftmaxTopK` in `EmitRouter` and `RouterReference`, adding `bias` to logits before selection and avoiding double-counting in route weights.
   - Added activation choice `"swiglu_oai"` with formula:
     $$\text{act} = \min(\text{gate}, \text{limit}) \cdot \sigma(1.702 \cdot \min(\text{gate}, \text{limit})) \cdot (\text{clamp}(\text{up}, -\text{limit}, \text{limit}) + 1.0)$$
   - Added `Flag("expert_bias")` with weight roles `kGateExpertsBias` (`"gate_experts_bias"`, `{expert_hidden, experts}`), `kUpExpertsBias` (`"up_experts_bias"`, `{expert_hidden, experts}`), and `kDownExpertsBias` (`"down_experts_bias"`, `{width, experts}`). Gathered by `routed.ids` and added to each routed expert's gate, up, and down projections in `EmitExperts` and `ExpertsReference`.
3. **`src/components/blocks.cc` (`head.linear`):**
   - Reordered logit scale application to precede softcap: `logits *= scale`, followed by `cap * tanh(logits / cap)`, preserving existing behavior when scale is 1.0 or softcap is unset while matching Muse Glimmer's scaling sequence.

## Architecture Mappings

Registered `GptOssMapping()`, `Mimo2Mapping()`, `Llama4Mapping()`, and `MuseGlimmerMapping()` in `src/spec/mappings/frontier.{h,cc}`, added to `src/spec/CMakeLists.txt`, and registered in `src/spec/mapping.cc`:
- `GptOssMapping()`: canonical architecture `"gpt-oss"`, source architectures `{"gpt_oss", "GptOssForCausalLM"}`.
- `Mimo2Mapping()`: canonical architecture `"mimo2"`, source architectures `{"mimo_v2", "MiMoV2ForCausalLM"}`.
- `Llama4Mapping()`: canonical architecture `"llama4"`, source architectures `{"llama4_text", "Llama4ForConditionalGeneration"}`.
- `MuseGlimmerMapping()`: canonical architecture `"muse-glimmer"`, source architectures `{"muse_glimmer", "MuseGlimmerForConditionalGeneration"}`.

## Test & Verification Evidence

1. **Component unit tests (`tests/unit/components_test.cc`):**
   - `DenseAttentionSeparateOutputGateMatchesReference`: verified attention with `separate_output_gate = true` against scalar reference (max difference < 1e-5).
   - `MoeSwigluOaiAndExpertBiasWithSoftmaxTopkMatchesReference`: verified MoE with `softmax_topk` router bias, `swiglu_oai` activation, and `expert_bias = true` against scalar reference (max difference < 1e-5).
   - `LinearHeadScaleAndSoftcapMatchesReference`: verified `head.linear` with combined `scale` and `softcap` against scalar reference (max difference < 1e-5).
   - All 88 tests in `unit.ComponentsTest` passed.
2. **Spec mapping and synthesis tests (`tests/unit/spec_test.cc`):**
   - `MappingTest.CompiledMappingsAreValid`: validated all compiled mappings.
   - `MappingTest.SynthesizeAndValidateGptOssMimo2Llama4AndMuseGlimmer`: synthesized synthetic sources for all 4 models and verified:
     - `spec::Synthesize` succeeds with expected parameters and layer types.
     - `components::ValidateSpec` passes with valid component contracts.
     - `components::StageLayout` allocates state layout successfully.
     - `components::BuildStep` builds executable graph step IR.
   - `MappingTest.RealStagedFrontierGgufCheckpointsInspectHeaders`: inspected staged GGUF checkpoint headers on `/mnt/llm` (`gpt-oss-20b-MXFP4.gguf`, `gpt-oss-120b-MXFP4.gguf`, `Llama-4-Scout-17B-16E-Instruct`, and `Muse-Glimmer-30B`), confirming exact architecture recognition.
   - All 44 tests in `unit.SpecTest` passed.
3. **Static code quality checks:**
   - `python3 tools/llmp_headers.py`: 0 errors.
   - `python3 tools/llmp_boundaries.py`: 774 files checked, 0 problems.
