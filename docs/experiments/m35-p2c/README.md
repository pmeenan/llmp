<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 P2c: EAGLE-3 drafter support for gpt-oss (`YaRN truncate:false` and joined-tap feature input)

## Summary

Enabled generic EAGLE-3 drafter import and execution on the shared component/spec/step engine (D-107):

1. **YaRN `truncate:false` in `Eagle3Mapping`** ([src/spec/mappings/drafters.cc](../../../src/spec/mappings/drafters.cc)):
   - Replaced the `rope.scaling.truncate == true` refusal with `LLMP_EAGLE3_YARN_KEY("yarn_truncate", "rope.scaling.truncate", kBool)`, passing `truncate: false` through to `attention.dense`'s shared `yarn_truncate` / `ir::RopeParams::yarn_unrounded` path.
2. **Joined-tap feature projection into per-row `kFeatures` state** ([src/components/inject.cc](../../../src/components/inject.cc), [src/components/step.cc](../../../src/components/step.cc)):
   - `embedding.eagle3` now declares a `target_writes` `StateKind::kFeatures` (`CellRule::kPerRow`, `row_carry = 1`) state contract (`EagleState`), `inject_reads` (`<tap>_0` .. `<tap>_{taps-1}`), and target-side `EagleInject` (matching vLLM's `combine_hidden_states`: concatenate target layer taps along dim 0, optional `input_norm`, `fc` projection, optional `fc_bias` and `norm_after_fc`).
   - `embedding.eagle3`'s drafter-side `EagleEmit` / `EagleReference` read the already-projected `[width, rows]` `kFeatures` input (supplied via `FeatureFrom::kTap` on pass 0 / catch-up and `FeatureFrom::kCarry` on subsequent autoregressive draft passes).
   - `src/components/step.cc` (`EmbeddingProjectsTap`) validates and emits target-side tap projections into the embedding's `target_writes` `kFeatures` state under `MtpDraft`, suppresses `narrow_at` when any layer at or after the narrow point is tapped (e.g., gpt-oss layer 35 for `eagle_aux_hidden_state_layer_ids = [24, 30, 36]`), and gathers `features` to `OutputRows()` when `!narrowed && ne(1) != ctx.outputs()`.
3. **Pre-norm feature carry in `norm.rms`** ([src/components/blocks.cc](../../../src/components/blocks.cc), [src/spec/mappings/drafters.cc](../../../src/spec/mappings/drafters.cc)):
   - Added optional `pre_norm_features` parameter to `norm.rms` (default `false`) to emit the pre-normalization stream as `features` (matching vLLM's `LlamaModel.forward` `hidden_prenorm` when `norm_output` is `false`), wired in `kEagle3Params` alongside `final_norm.features = true` and `output.gather = true`.

## Verification & Measurements

### Local workstation (`x86_64`, `cpu` preset under `hostlock shared`)
- `python3 tools/llmp_boundaries.py`: `923 files, 0 problem(s)`.
- `clang-format --dry-run --Werror` on all modified C++ files: clean.
- `drafter_pipeline_test`: **19/19 passed** (including `ArchivedEagle3ComposesOntoAGptOssTarget` on real `/mnt/llm/checkpoints/hf/nvidia/gpt-oss-120b-Eagle3-v3@975baaff`, `NormRmsPreNormFeaturesParity`, `Eagle3YarnUnroundedRopeParity`, and `Eagle3JoinedTapCompositionBuildsTargetAndDrafterSteps`).
- `ctest -R "^unit\.(SpecTest|ImportTest|ComponentsTest|DrafterPipelineTest|CatalogReference)"`: **144/144 passed**.
- `ctest -R "StateContractTest|DecodingTest|ModelRunner"`: **80/80 passed** (22 + 58).
- `gpt_oss_rope_test`: **2/2 passed**.

### `spark-b` (`spark-56f5`, GB10, `spark-native` preset, `~/src/llmp-p2c`, `--owner p2c`)

| Job | Class | Ticket | Result | Notes |
| --- | --- | --- | --- | --- |
| `p2c-build4` | `--shared --mem 16G` | 2902 | `done (rc 0)` (69 s) | Built `llmp`, `llmp-runtime`, `drafter_pipeline_test`, `components_catalog_gpu_test`; `drafter_pipeline_test` **19/19 passed**; imported `nvidia/gpt-oss-120b-Eagle3-v3@975baaff` against `gpt-oss-120b-MXFP4` (`86c33c0c...`) → published `e2cc7da6bcb2aba8edc4f16d9d8810942e809a3c86abc7167c0f96b96e4fb3c6`. |
| `p2c-gpu` | `--gpu-functional --mem 80G` | 2910 | `done (rc 0)` (38 s) | Ran `gpt-oss-120b-MXFP4` plain vs `gpt-oss-120b-MXFP4` + `e2cc7da6...` EAGLE-3 (`speculation = true, draft_rows = 3, context = 4096, prefill_chunk = 1024, max_slots = 1`) over 3 greedy 64-token prompts. |
| `p2c-catgpu` | `--gpu-functional --mem 12G` | 2917 | `done (rc 0)` | `components_catalog_gpu_test` (`EveryCatalogComponentAndFormatMatchesCpuReferenceOnGpu` and all 5 suite tests) passed on GB10. |

### End-to-end speculative sanity (`p2c-gpu` on `spark-b`)
- **Target artifact:** `86c33c0c49bdae66c9f9cfc1f689b03619176b6bf72858cc85c280597f6574dd` (`gpt-oss-120b-MXFP4.gguf`)
- **Drafter artifact:** `e2cc7da6bcb2aba8edc4f16d9d8810942e809a3c86abc7167c0f96b96e4fb3c6` (`nvidia/gpt-oss-120b-Eagle3-v3@975baaff`, BF16, `--component eagle3`)
- **Speculative execution (`draft_rows = 3`):**
  - `speculative_units = 16`, `drafted = 48`, `accepted = 27`, `discarded = 0`
  - **Token acceptance rate:** `27 / 48 = 56.25%` (`1.688` accepted drafts / unit, `2.688` total tokens / verify step)
  - **Adaptive wave telemetry (`waves[width=1]`):** `speculative = 16`, `plain = 143`, `cost = 3.148`, `kept = 2.179` (with the BF16 drafter at C1 `draft_rows = 3`, the adaptive policy measured `cost > kept` and fell back to plain decode after exploration, confirming full integration with `SpeedPolicy`).
  - **Greedy agreement:** `2 / 3` prompts byte-identical across all 64 tokens; prompt 0 diverged at one near-tie between 1-row plain decode and 4-row verify matmul rounding while staying coherent.

## Follow-ups
- Quantized EAGLE-3 GGUF (`eagle3-gpt-oss-120b-Q8_0.gguf`) and/or C2/C4 wave timing to push `cost < kept` under exclusive `--gpu` timing gates.
- `d2t` draft-to-target vocabulary table support when an archived checkpoint carrying `d2t` lands (EAGLE3-f).
