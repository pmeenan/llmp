<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Legacy-Tier & 1-Bit / 2-Bit Bonsai Model Qualification Report

- **Prospective Protocol:** `/tmp/protocol-m35-legacy-and-bonsai-model-qualification.md`
- **Protocol SHA-256:** `71142624b297f6c827ff298cd39e0a80c807fe48c71b8bce02b7dc5ca6becb28`
- **Target Worktree:** `/home/pmeenan/src/llmp-iq1-packed`

## 1. Summary of Changes

This spike qualifies the four approved legacy GGUF fixtures (~17.9 GB) and the PrismML 1-bit / 2-bit Bonsai models across `import::ReadGguf` -> `import::Normalize` -> `components::ValidateSpec` -> `components::StageLayout` -> `components::BuildStep`, and establishes an explicit refusal guard against rotated Hadamard weights:

1. **GGUF Encoding Registration for Q2_0 (`src/format/encoding.cc`):**
   - Corrected `Encoding::kQ2_0` (GGML type 42) block parameters from `(64, 18)` to `Ggml(Encoding::kQ2_0, "q2_0", 42, 128, 34)` (128 elements per block: 32 bytes of 2-bit ternary codes + 2 bytes FP16 scale).
   - Matches the upstream GGML definition in `ggml-common.h` and aligns byte-for-byte across all 851 tensors of `Ternary-Bonsai-27B-Q2_0.gguf`.

2. **Rotated Hadamard Bonsai Refusal Guard (`src/import/readers/gguf.cc`):**
   - The PrismML `Ternary-Bonsai-2` model card explicitly warns that rotated Hadamard weights (`PQ2_0` / `PTQ1_0`) loaded without their specialized Hadamard transform execute silently and produce complete garbage.
   - Added guards in `import::ReadGguf` refusing these checkpoints immediately with `Rule::kUnsupported` and diagnostic `"rotated Hadamard Bonsai weights are unsupported"` when encountering:
     - `prism.hadamard.*` metadata keys (e.g. `prism.hadamard.transform`).
     - `general.file_type` equal to 141 (`PQ2_0`) or 143 (`PTQ1_0`).
     - GGML tensor types 142 (`GGML_TYPE_PQ2_0`) or 143 (`GGML_TYPE_PTQ1_0`).

3. **Declarative Mapping Extensions (`src/spec/mappings/dense.cc`, `src/spec/mappings/qwen35.cc`):**
   - **Phi-3.5 (`dense.cc`):** Enabled `FromTensor("attention", "longrope", "rope_factors_short.weight")` and made LongRoPE scaling factors (`rope_factor`, `yarn_context`, `attn_factor`) read directly from `rope.scaling.*` metadata when present, allowing real llama.cpp converted checkpoints (which omit explicit `rope.scaling.type = "longrope"`) to normalize cleanly.
   - **Command-R 7B (`dense.cc`):** Added `kCohere2Auxiliary` with `cohere2.vocab_size` and `command-r.vocab_size` matching `names::kTokenEmbd.gguf` to normalize vocabulary metadata without unconsumed semantic metadata errors.
   - **Bonsai 27B / Qwen3.5 (`qwen35.cc`):**
     - Added `.layer_type_interval_key = "full_attention_interval"` to `kQwen35Mapping`, resolving `full_attention_interval: 4` into the standard `"lllf"` layer schedule.
     - Added `kQwen35Auxiliary` with `qwen35.ssm.inner_size` and `ssm.inner_size`.
     - Bound `rope.dimension_sections` to `rope.dimension_count` (64).
     - Added fallback `blk.{layer}.post_attention_norm.weight` for `names::kFfnNorm.gguf`.

## 2. Qualified Fixtures

### Four Approved Legacy GGUF Fixtures

| Model | Checkpoint File | Arch | Size | Status |
| --- | --- | --- | --- | --- |
| **Gemma 3 4B QAT** | `ggml-org/gemma-3-4b-it-qat-GGUF@bbcac0d0/gemma-3-4b-it-qat-Q4_0.gguf` | `gemma3` | 2.53 GB | PASSED (Spec, Layout, BuildStep) |
| **Gemma 2 2B** | `bartowski/gemma-2-2b-it-GGUF@855f67ca/gemma-2-2b-it-Q8_0.gguf` | `gemma2` | 2.78 GB | PASSED (Spec, Layout, BuildStep) |
| **Phi-3.5 mini instruct** | `bartowski/Phi-3.5-mini-instruct-GGUF@6d70da17/Phi-3.5-mini-instruct-Q8_0.gguf` | `phi3` | 4.06 GB | PASSED (Spec, Layout, BuildStep) |
| **Command-R 7B (12-2024)** | `bartowski/c4ai-command-r7b-12-2024-GGUF@bfc7a934/c4ai-command-r7b-12-2024-Q8_0.gguf` | `cohere2` | 8.01 GB | PASSED (Spec, Layout, BuildStep) |

### PrismML 1-Bit & 2-Bit Bonsai Fixtures

| Model | Checkpoint File | Arch | Format | Status |
| --- | --- | --- | --- | --- |
| **Bonsai-27B** | `prism-ml/Bonsai-27B-gguf@f10afb35/Bonsai-27B-Q1_0.gguf` | `qwen35` | 1-bit `Q1_0` | PASSED (Spec, Layout, BuildStep) |
| **Bonsai-27B Drafter** | `prism-ml/Bonsai-27B-gguf@f10afb35/Bonsai-27B-dspark-Q4_1.gguf` | `dspark` | 4-bit `Q4_1` | PASSED (ReadGguf) |
| **Ternary-Bonsai-27B** | `prism-ml/Ternary-Bonsai-27B-gguf@86e89f34/Ternary-Bonsai-27B-Q2_0.gguf` | `qwen35` | 2-bit `Q2_0` | PASSED (Spec, Layout, BuildStep) |
| **Ternary-Bonsai-27B Drafter** | `prism-ml/Ternary-Bonsai-27B-gguf@86e89f34/Ternary-Bonsai-27B-dspark-Q4_1.gguf` | `dspark` | 4-bit `Q4_1` | PASSED (ReadGguf) |

### Refused Rotated Hadamard Checkpoints

| Model | Checkpoint File | Refusal Trigger | Result |
| --- | --- | --- | --- |
| **Ternary-Bonsai-2-27B PQ2_0** | `prism-ml/Ternary-Bonsai-2-27B-gguf@b072e1d3/Ternary-Bonsai-2-27B-PQ2_0.gguf` | `file_type: 141`, `tensor: 142` | `Rule::kUnsupported` ("rotated Hadamard Bonsai weights are unsupported") |
| **Ternary-Bonsai-2-27B PTQ1_0** | `prism-ml/Ternary-Bonsai-2-27B-gguf@b072e1d3/Ternary-Bonsai-2-27B-PTQ1_0.gguf` | `file_type: 143`, `tensor: 143` | `Rule::kUnsupported` ("rotated Hadamard Bonsai weights are unsupported") |
| **Ternary-Bonsai-27B PQ2_0** | `prism-ml/Ternary-Bonsai-27B-gguf@86e89f34/Ternary-Bonsai-27B-PQ2_0.gguf` | `file_type: 141`, `tensor: 142` | `Rule::kUnsupported` ("rotated Hadamard Bonsai weights are unsupported") |

## 3. Verification

- Executed `legacy_bonsai_qualification_test`:
  - `LegacyBonsaiQualificationTest.EncodingRegistration`: PASSED (Q1_0 128 elements / 18 bytes, Q2_0 128 elements / 34 bytes)
  - `LegacyBonsaiQualificationTest.SyntheticRotatedHadamardGuardRefusals`: PASSED (5/5 synthetic triggers refused with `Rule::kUnsupported`)
  - `LegacyBonsaiQualificationTest.LegacyApprovedGgufFixtures`: PASSED (4/4 real fixtures through ReadGguf -> Normalize -> ValidateSpec -> StageLayout -> BuildStep)
  - `LegacyBonsaiQualificationTest.BonsaiGgufFixtures`: PASSED (2/2 real Bonsai fixtures through ReadGguf -> Normalize -> ValidateSpec -> StageLayout -> BuildStep)
  - `LegacyBonsaiQualificationTest.BonsaiDsparkDrafterFixtures`: PASSED (2/2 DSpark drafters through ReadGguf)
  - `LegacyBonsaiQualificationTest.RotatedHadamardBonsaiRefused`: PASSED (3/3 real rotated checkpoints rejected with explicit diagnostic)
