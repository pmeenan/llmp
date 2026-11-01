<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 EXL3 MoE & Checkpoint Qualification Report

- **Prospective Protocol:** `/tmp/protocol-m35-exl3-moe-and-checkpoint-qualification.md`
- **Protocol SHA-256:** `117b1f0ad0293193d0f26858e7604ffb952a68a805ff09776dbf02c37015d7bb`
- **Target Worktree:** `/home/pmeenan/src/llmp-u7a-hc-post`

## 1. Summary of Qualification & Implementation

This spike qualifies all 18 archived M3.5 EXL3 checkpoints across dense and MoE model families, bitrates (2.0 to 4.10 bpw, including fractional bitrates), codebooks (`mcg` and `mul1`), and routed expert structures:

1. **Fractional Bitrate & Half-Bit EXL3 Trellis Support (`src/format/encoding.{h,cc}`, `src/format/tensor_format.cc`, `src/artifact/format_json.cc`, `src/import/readers/exl3.cc`, `src/ir/graph.cc`):**
   - Added `bool half_bit = false;` to `format::EncodingParams`, supporting fractional bitrates such as 2.5 bpw where `last % 16 == 8` (e.g. `MiMo-V2.6-Flash-RL-exl3` with trellis tile depth 40).
   - Updated `MatrixParts()` for `Layout::kExl3Tiles` (`tile_bytes = 32U * f.params.k_bits + (f.params.half_bit ? 16U : 0U)`), JSON artifact serialization/deserialization, and IR graph hasher.

2. **Native Mapping Support for EXL3 Multi-Part Matrices (`src/import/source_mapping.cc`, `src/import/normalize.cc`, `src/spec/mapping.cc`, `src/spec/mappings/gemma4.cc`, `src/spec/mappings/qwen35.cc`):**
   - In `src/import/source_mapping.cc`: Removed legacy restriction rejecting `(container == "exl3" && r.any_part)`, enabling EXL3 dialects to use canonical `.weight` rules with `any_part = true`.
   - In `src/import/normalize.cc`:
     - Normalized `.trellis`, `.suh`, `.svh`, `.mcg`, and `.mul1` into `.weight` in `WeightName()` and `TensorName()`.
     - In `PartName()`: `kCodes` outputs the canonical `.weight` tensor name, while companion parts output `.suh`, `.svh`, `.mcg`.
     - `IndexedSource()` returns true for modern non-dense EXL3 architectures (Gemma 4, Qwen 3.5, Mistral 3, MiMo, etc.).
   - In `src/spec/mapping.cc`:
     - Extended `CompanionStem` to accept `kInputSigns`, `kOutputSigns`, and `kCodebookMarker` along with suffixes `.suh`, `.svh`, `.mcg`, and `.mul1`.
   - In `src/spec/mappings/gemma4.cc`:
     - Added `"exl3"` to `kGemma4Containers` and registered `Gemma4NativeDialect("gemma4_text", "exl3")` and `Gemma4NativeDialect("gemma4", "exl3")`.
     - Added `FromTensorDim` fallbacks for `expert_hidden` (from `names::kFfnDownExps.gguf` axis -1) and `hidden` (from `names::kFfnGate.gguf` axis 0) to correctly handle EXL3 quantization-padded dimensions (e.g., 768 intermediate size for MoE experts, 2176 for dense GLU).

3. **Qualification Coverage across All 18 Archived EXL3 Checkpoints:**
   - `benthecarman/MiMo-V2.6-Flash-RL-exl3@5ae87b830eb950c705967aea6130601a8e1f74a5` (`mimo_v2`, 2.5 bpw half-bit, hybrid dense + MoE)
   - `turboderp/Mistral-Small-4-119B-2603-exl3@0c2fc726b6be9359236c75eed71eda97ddc2a156` (`mistral3`, 3.03 bpw `mul1`)
   - `turboderp/Mistral-Small-4-119B-2603-exl3@1aabb209e7961258acea420e9e62b45c5bb80351` (`mistral3`, 4.03 bpw `mul1`)
   - `turboderp/Mistral-Small-4-119B-2603-exl3@2a11afcd95023bbe7e840cfe9978e85d6526c6d1` (`mistral3`, 2.03 bpw `mul1`)
   - `turboderp/Muse-Glimmer-30B-exl3@cbe266d6c3be4476bf7f47ae7cf8402d990a2bdc` (`muse_glimmer`, 4.0 bpw `mul1`)
   - `turboderp/Qwen3.8-27B-exl3@113cf7ab958054860e43fb7f3063b1af19171095` (`qwen3_5`, 4.0 bpw `mul1`)
   - `turboderp/Qwen3.8-27B-exl3@86b95530f9d365d90dd24d01a997a8de0cdf6c55` (`qwen3_5`, 3.0 bpw `mul1`)
   - `turboderp/Qwen3.8-Flash-Next-exl3@69e33439ae950f17bcbe95c98f117d80f759ab6d` (`qwen4_exp`, 3.05 bpw `mul1`)
   - `turboderp/gemma-4-26B-A4B-it-exl3@5b468457d26d607826eade1abd086dc9119000f2` (`gemma4`, 2.54 bpw `mcg`, 128-expert MoE)
   - `turboderp/gemma-4-26B-A4B-it-exl3@7102602329b793263e5490c7a575d5364e6052cb` (`gemma4`, 4.10 bpw `mcg`, 128-expert MoE)
   - `turboderp/gemma-4-26B-A4B-it-exl3@d20a0b4062b632525d9e2263a170e9b0de1cbde4` (`gemma4`, 2.10 bpw `mcg`, 128-expert MoE)
   - `turboderp/gemma-4-26B-A4B-it-exl3@fcd233b05c0b89563035be29e26d681fbf2bcc1d` (`gemma4`, 3.10 bpw `mcg`, 128-expert MoE)
   - `turboderp/gemma-4-31b-it-exl3@13e18523c7f3114b020544e4e5639e56c71d0c3a` (`gemma4`, 4.00 bpw `mul1`)
   - `turboderp/gemma-4-31b-it-exl3@37c1d76c7d1a43592f97078478948447e1f98cea` (`gemma4`, 2.00 bpw `mul1`)
   - `turboderp/gemma-4-31b-it-exl3@5b4652179c3b1ffc88d108e9181151f94f0bbb46` (`gemma4`, 3.00 bpw `mul1`)
   - `turboderp/gemma-4-31b-it-exl3@d27c062bce9ded8a4468524d987826a048c98a91` (`gemma4`, 3.00 bpw `mcg`)
   - `turboderp/gemma-4-31b-it-exl3@d72250d4ee4c0f348a788287dbba332be43931b7` (`gemma4`, 2.50 bpw `mul1`)
   - `turboderp/gpt-oss-120b-exl3@2afc5709f5cd74889dbf1ce0932b03f33edec515` (`gpt_oss`, 4.02 bpw `mul1`, per-expert bias)

4. **Qualification Tests Added (`tests/unit/import_test.cc`):**
   - `ImportRealArchivesTest.ReadAllArchivedM35Exl3Checkpoints`: Passes across all 18 archived EXL3 checkpoints in 11.0s.
   - `ImportRealArchivesTest.NormalizeGemma4DenseAndMoeExl3Checkpoints`: Passes across `gemma-4-31b-it-exl3` (`mul1` and `mcg`) and `gemma-4-26B-A4B-it-exl3` (MoE with 128 routed experts per layer) in 1.89s, verifying `import::Normalize` and `components::ValidateSpec`.

## 2. Verification Results

- `tests/unit/import_test --gtest_filter="*ReadAllArchivedM35Exl3Checkpoints*:*NormalizeGemma4DenseAndMoeExl3Checkpoints*"`: PASSED (2/2 tests, 12.9s)
- `tests/unit/spec_test` (with `LLMP_TEST_DATA`): PASSED (46/46 tests, 2.24s)
- `tests/unit/components_test` (with `LLMP_TEST_DATA`): PASSED (92/92 tests, 0.61s)
- `python3 tools/llmp_headers.py`: PASSED (0 problems)
- `python3 tools/llmp_boundaries.py`: PASSED (792 files, 0 problems)
- `git diff --check`: PASSED (clean, 0 whitespace errors)
