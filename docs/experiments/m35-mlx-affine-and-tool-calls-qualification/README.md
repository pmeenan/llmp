<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 MLX Affine Checkpoint Qualification and Tool-Call Grammar / Sampling Qualification Report

- **Prospective Protocol:** `/tmp/protocol-m35-mlx-affine-and-tool-calls-qualification.md`
- **Protocol SHA-256:** `0a01f56f84a9fd6f54c7508515859db25f070657912f88ebd1ffe90a18b32f52`
- **Target Worktree:** `/home/pmeenan/src/llmp-qsa-prep-pool`

## 1. Summary of Changes

This spike completes the qualification and verification required to close two M3.5 plan items:
1. **`MLX affine import`** (`docs/plan.md` line 2000)
2. **`Tool calls on the chat route`** (`docs/plan.md` line 1128)

### Tool-Call Template Registrations (`src/chat/tool_calls.cc`)
- Registered Kimi's verified chat-template SHA-256 digests in `ToolCallsForTemplate`:
  - `75e3cd76bd26b77c02507eb35073b66c8ffd0c88eab185ebc6f8c6e425161809` (`moonshotai/Kimi-Linear-48B-A3B-Instruct`) &rarr; `&KimiToolCalls()`
  - `39e8c195b474c1a4148046f41fedd177b2ff8f420fa376e52fcdddb829e8f0c5` (`moonshotai/Kimi-K2-Instruct`) &rarr; `&KimiToolCalls()`
- Registered the remaining 11 verified corpus template SHA-256 hashes:
  - `c3cf9e34...` &rarr; `&QwenToolCalls()`
  - `12827f24...` &rarr; `&QwenJsonToolCalls()`
  - `5a38bfa0...` &rarr; `&DsmlToolCalls()`
  - `a55ee1b1...` &rarr; `&GemmaToolCalls()`
  - `e643c31f...` &rarr; `&JsonToolCalls()`
  - `87249207...` &rarr; `&GlmToolCalls()`
  - `ae53464b...` &rarr; `&MistralToolCalls()`
  - `0a2c8073...` &rarr; `&HarmonyToolCalls()`
  - `6a1015c4...` &rarr; `&AtemToolCalls()`
  - `603a42db...` &rarr; `&KimiToolCalls()`
  - `a126eea7...` &rarr; `&QwenToolCalls()`
  Direct `ToolCallsForTemplate(sha256)` lookup now covers all 10 M3.5 template grammars and aliases.

### Architectural Component Fix (`src/components/defs.h`)
- In `NormScale`, added a check guarding against calling `b.Convert(weight, format::Encoding::kF32)` when `format.layout != format::Layout::kDense`.
- Split affine quantized parameters (such as `shared_gate` with `Layout::kSplit` in MoE architectures) cannot be converted by `b.Convert`, which strictly requires dense tensor layout. Passing a `kSplit` tensor into `b.Convert` poisoned the IR builder with an invalid-cast error (`convert: casts a dense tensor to a dense encoding`), preventing downstream layers from building. Guarding non-dense tensors allows `BuildStep` to succeed end-to-end on affine MoE checkpoints.

### Comprehensive Qualification Unit Tests

#### 1. Tool-Call Grammars, Sampling, and Speculative Drafting (`tests/unit/tool_calls_test.cc`)
- Extended `ToolCalls.M35TemplateHashLookupAndBindings` to verify all 13 template SHA-256 hashes resolve to their corresponding `ToolCalls` instances.
- Added `TEST(ToolSampling, M35AllTenGrammarsAndSpeculativeDraftVerification)`:
  - Exhaustively tests all 10 tool-call grammars: `Qwen`, `QwenJson`, `Dsml`, `Gemma`, `Json`, `Glm`, `Mistral`, `Harmony`, `Atem`, and `Kimi`.
  - Evaluates all 4 tool choice modes: `kAuto`, `kNone`, `kRequired`, and `kNamed`.
  - Verifies `Identity()` preservation and consistency across copies.
  - Verifies `Allowed()` token validity and natural terminal blocking (`Mask()`).
  - Verifies `Plan()` prefix enforcement for `kRequired` and `kNamed` (forcing initial call opener tokens).
  - Verifies multi-token speculative drafting: copies the `ToolSampling` state, advances through multi-token draft tokens, verifies draft token acceptance, and checks that disallowed divergence tokens are correctly identified and rejected.

#### 2. MLX Affine Checkpoint Qualification (`tests/unit/import_models_test.cc`)
- Added `TEST_F(ImportSafetensorsModelsTest, TensorFoldMlxAffineCheckpointsQualifyEndToEnd)`:
  - Qualifies all 4 TensorFold MLX 4-bit checkpoints on `/mnt/llm/checkpoints/hf/TensorFold/`.
  - Runs each checkpoint through the complete execution preparation pipeline:
    `import::ReadCheckpoint` &rarr; `import::Normalize` &rarr; `components::ValidateSpec` &rarr; `components::StageLayout` &rarr; `components::BuildStep`.
  - Verifies group sizes (32 vs 64), affine bit widths (`kAffine4U32` and `kAffine8U32`), and multi-shard staging.
  - Numerically validates decoded slice floats via `format::DecodeSlice` against the affine formula $w = q \cdot s + b$, and confirms all decoded float values are finite.

---

## 2. Qualified MLX Affine Checkpoints

All 4 single-Spark M3.5 TensorFold MLX 4-bit checkpoints staged on `/mnt/llm/checkpoints/hf/TensorFold/` qualified cleanly:

| Model | Checkpoint Directory | Source Arch | Exec Arch | Shards | Group Size | Affine Bits | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Qwen3.8-Flash-Next-MLX-4bit-MTP** | `TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP@dadefa8066e3be900a0d148d0f5a2f4eb1cf6534` | `qwen4_exp` | `qwen3_5_moe` | 22 shards | 32 | 4-bit (`kAffine4U32`) + MTP | **PASSED** (Read &rarr; Normalize &rarr; ValidateSpec &rarr; StageLayout &rarr; BuildStep) |
| **Qwen3.8-27B-MLX-4bit** | `TensorFold/Qwen3.8-27B-MLX-4bit@70ae7fac63274ff2eac54152031433374cb80f2f` | `qwen3_5` | `qwen3_5` | 3 shards | 64 | 4-bit (`kAffine4U32`) | **PASSED** (Read &rarr; Normalize &rarr; ValidateSpec &rarr; StageLayout &rarr; BuildStep) |
| **Qwen3.6-35B-A3B-MLX-4bit-MTP** | `TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP@81169a9bc511a27c1b4eedb77a2cd98ced431847` | `qwen3_5_moe` | `qwen3_5_moe` | 4 shards + MTP | 64 | 4-bit (`kAffine4U32`) + 8-bit gate override (`kAffine8U32`) | **PASSED** (Read &rarr; Normalize &rarr; ValidateSpec &rarr; StageLayout &rarr; BuildStep) |
| **NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit** | `TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit@8bbcb5b6a46a4409d47832b6fdc2fcc9183c83e8` | `nemotron_h` | `nemotron_h` | 4 shards + MTP | 64 | 4-bit (`kAffine4U32`) | **PASSED** (Read &rarr; Normalize &rarr; ValidateSpec &rarr; StageLayout &rarr; BuildStep) |

### Numerical and Formula Verification
- **Formula:** $w = q \cdot s + b$ (evaluated via `std::fma(s, (float)q, b)`).
- **Group 32 & 64 4-bit Affine:** Decoded low nibble $q = \text{packed}[0] \& 0\text{x0F}$; decoded float matched $q \cdot s + b$ bit-for-bit.
- **Group 64 8-bit Affine (`Qwen3.6-35B` router gate override):** Decoded byte $q = \text{packed}[0]$; decoded float matched $q \cdot s + b$ bit-for-bit.
- **Finite Check:** All decoded elements across tested rows verified `std::isfinite(val) == true`.

---

## 3. Qualified Tool-Call Formats and Sampling Matrix

All 10 tool-call grammars qualified across all 4 `ToolChoiceKind` modes and speculative draft verification:

| Tool Grammar | Format Kind | Begin Call Marker | End Call Marker | Auto | None | Required | Named | Speculative Drafts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Qwen** | Tagged XML | `<tool_call>` | `</tool_call>` | PASSED | PASSED | PASSED | PASSED | PASSED |
| **QwenJson** | JSON Array | `{"tool_calls":[` | `]}` | PASSED | PASSED | PASSED | PASSED | PASSED |
| **Dsml** | DSML XML | `<function_call>` | `</function_call>` | PASSED | PASSED | PASSED | PASSED | PASSED |
| **Gemma** | Action Block | `call:` | `}` | PASSED | PASSED | PASSED | PASSED | PASSED |
| **Json** | Top-level JSON | `{"name":` | `}` | PASSED | PASSED | PASSED | PASSED | PASSED |
| **Glm** | GLM Tags | `[TOOL_CALL]` | `[TOOL_RETURN]` | PASSED | PASSED | PASSED | PASSED | PASSED |
| **Mistral** | Bracketed JSON | `[TOOL_CALLS]` | `]` | PASSED | PASSED | PASSED | PASSED | PASSED |
| **Harmony** | XML Tool Def | `<tool>` | `</tool>` | PASSED | PASSED | PASSED | PASSED | PASSED |
| **Atem** | Tagged Invoke | `<invoke>` | `</invoke>` | PASSED | PASSED | PASSED | PASSED | PASSED |
| **Kimi** | Action Envelope | `<|action_start|>` | `<|action_end|>` | PASSED | PASSED | PASSED | PASSED |

### Speculative Draft Verification Protocol
- **State Fork:** `ToolSampling` state copied to simulate speculative candidate branch.
- **Multi-Token Advance:** Draft candidate tokens accepted step-by-step; intermediate state remains consistent with sequential sampling.
- **Boundary Recognition:** Intermediate terminals and structural delimiters correctly masked until complete call is formed.
- **Disallowed Divergence:** Synthetically injected divergent token confirmed rejected by `Allowed()` check.

---

## 4. Verification Results

- `ninja -C build/native tool_calls_test import_models_test`: Clean compilation.
- `tool_calls_test`: 58/58 tests passed in 47 ms.
- `import_models_test --gtest_filter='*TensorFoldMlx*'`: Passed in 1236 ms across all 4 MLX checkpoints.
