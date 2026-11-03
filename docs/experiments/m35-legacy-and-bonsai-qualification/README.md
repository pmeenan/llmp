<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Legacy-Tier & 1-Bit / 2-Bit Bonsai Model Qualification Report

- **Protocol SHA-256:** `71142624b297f6c827ff298cd39e0a80c807fe48c71b8bce02b7dc5ca6becb28`

## 1. Summary of Changes

This spike qualifies the four approved legacy GGUF fixtures (~17.9 GB) and the PrismML 1-bit / 2-bit Bonsai models across `import::ReadGguf` -> `import::Normalize` -> `components::ValidateSpec` -> `components::StageLayout` -> `components::BuildStep`, and establishes an explicit refusal guard against rotated Hadamard weights:

1. **GGUF Encoding Definitions for `Q2_0` and `PQ2_0` (`src/format/encoding.cc`):**
   - Kept upstream `Encoding::kQ2_0` (GGML type 42) at `(64, 18)` (`ggml-common.h`), and added `Encoding::kPq2_0` (`block_elements = 128`, `block_bytes = 34`: 2 bytes leading FP16 scale `d` + 32 bytes sequential 2-bit codes `(q - 1) * d`) for PrismML's unrotated 2-bit Bonsai pack (tensor type 142, or tensor type 42 when file-wide tensor offset deltas prove 128/34 geometry).
   - Aligns byte-for-byte across all 851 tensors of both `Ternary-Bonsai-27B-Q2_0.gguf` and `Ternary-Bonsai-27B-PQ2_0.gguf`.

2. **Rotated Hadamard Bonsai Refusal Guard (`src/import/readers/gguf.cc`):**
   - The PrismML `Ternary-Bonsai-2` model card explicitly warns that rotated Hadamard weights (`PQ2_0` / `PTQ1_0`) loaded without their specialized Hadamard transform execute silently and produce complete garbage.
   - Added a guard in `import::ReadGguf` refusing checkpoints immediately with `Rule::kUnsupported` and diagnostic `"rotated Hadamard Bonsai weights are unsupported"` when encountering `prism.hadamard.*` metadata keys (e.g. `prism.hadamard.transform`), while admitting unrotated `PQ2_0` (type 142 or disambiguated type 42) checkpoints that lack `prism.hadamard.*` metadata.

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
| **Ternary-Bonsai-27B Q2_0** | `prism-ml/Ternary-Bonsai-27B-gguf@86e89f34/Ternary-Bonsai-27B-Q2_0.gguf` | `qwen35` | 2-bit `kPq2_0` (type 42) | PASSED (Spec, Layout, BuildStep) |
| **Ternary-Bonsai-27B PQ2_0** | `prism-ml/Ternary-Bonsai-27B-gguf@86e89f34/Ternary-Bonsai-27B-PQ2_0.gguf` | `qwen35` | 2-bit `kPq2_0` (type 142) | PASSED (Spec, Layout, BuildStep) |
| **Ternary-Bonsai-27B Drafter** | `prism-ml/Ternary-Bonsai-27B-gguf@86e89f34/Ternary-Bonsai-27B-dspark-Q4_1.gguf` | `dspark` | 4-bit `Q4_1` | PASSED (ReadGguf) |

### Refused Rotated Hadamard Checkpoints

| Model | Checkpoint File | Refusal Trigger | Result |
| --- | --- | --- | --- |
| **Ternary-Bonsai-2-27B PQ2_0** | `prism-ml/Ternary-Bonsai-2-27B-gguf@b072e1d3/Ternary-Bonsai-2-27B-PQ2_0.gguf` | `prism.hadamard.*` metadata | `Rule::kUnsupported` ("rotated Hadamard Bonsai weights are unsupported") |
| **Ternary-Bonsai-2-27B PTQ1_0** | `prism-ml/Ternary-Bonsai-2-27B-gguf@b072e1d3/Ternary-Bonsai-2-27B-PTQ1_0.gguf` | `prism.hadamard.*` metadata | `Rule::kUnsupported` ("rotated Hadamard Bonsai weights are unsupported") |

## 3. Verification

- Executed `legacy_bonsai_qualification_test`:
  - `LegacyBonsaiQualificationTest.EncodingRegistration`: PASSED (Q1_0 128 elements / 18 bytes, Q2_0 64 elements / 18 bytes, PQ2_0 128 elements / 34 bytes)
  - `LegacyBonsaiQualificationTest.SyntheticRotatedHadamardGuardRefusals`: PASSED (synthetic `prism.hadamard.*` and unknown type 143 triggers refused with `Rule::kUnsupported`; file-wide type-42 disambiguation verified)
  - `LegacyBonsaiQualificationModelsTest.LegacyApprovedGgufFixtures`: PASSED (4/4 real fixtures through ReadGguf -> Normalize -> ValidateSpec -> StageLayout -> BuildStep)
  - `LegacyBonsaiQualificationModelsTest.BonsaiGgufFixtures`: PASSED (3/3 real Bonsai fixtures `Bonsai-27B-Q1_0`, `Ternary-Bonsai-27B-Q2_0`, `Ternary-Bonsai-27B-PQ2_0` through ReadGguf -> Normalize -> ValidateSpec -> StageLayout -> BuildStep, with identical decoded rows between `Q2_0` and `PQ2_0`)
  - `LegacyBonsaiQualificationModelsTest.BonsaiDsparkDrafterFixtures`: PASSED (2/2 DSpark drafters through ReadGguf)
  - `LegacyBonsaiQualificationModelsTest.RotatedHadamardBonsaiRefused`: PASSED (2/2 real rotated Bonsai-2 checkpoints carrying `prism.hadamard.*` rejected with explicit diagnostic)
