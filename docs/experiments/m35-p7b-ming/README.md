<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Slice P7b-Ming — `Ming-Image-0.1-Design` 5-Component Pipeline Bring-Up

## Summary

Slice **P7b-Ming** brings up **`Ming-Image-0.1-Design`** (`inclusionAI/Ming-Image-0.1-Design@208087ada1486931692c1896f38d4cd16ff3df82`) end-to-end on the shared native engine (`/v1/images/generations` and `EngineImage`), reusing the shared declarative spec, importer, IR, CUDA kernel, and staged image execution infrastructure (D-107, D-128).

### What Landed

- **IR, reference executor, and GGML/CUDA primitives:**
  - Group-limited top-k sigmoid MoE routing (`n_group`, `topk_group`) and 2D per-row router bias (`src/ir/{op.h,infer.cc}`, `src/kernels/reference/exec.cc`, `src/kernels/ggml/{llmp_ops.{h,cc},mqa_fast.cu,lower.cc,capabilities.cc}`).
  - Multi-section video RoPE (`RopeMode::kVideoMulti` / `llmp.rope.video_multi` CUDA kernel in `src/kernels/ggml/{mqa_fast.cu,llmp_ops.{h,cc},lower.cc,capabilities.cc,recipe_entries.inc}`).
  - Stateless GGML lowering admission for pure MoE ops (`Op::kRoute`, `Op::kExpertSort`, `Op::kMatMulId`, `Op::kExpertReduce`, `FusedKind::kMoeCombine`, `FusedKind::kMoeExperts`) and bit-preserving `BF16` `ggml.cont` (`CopyU16ContKernel` in `src/kernels/ggml/{ops.cu,validate.cc,capabilities.cc}`).
- **Shared components (`src/components/`):**
  - `ffn.moe`: dual modality router (`dual_router`, `image_router`, `image_router_bias`), group-limited top-k routing, and spatial stage support (`kFfnMoeSpatial` with `optional_carry` + `infer_three` in `src/components/{moe.{h,cc},spatial.cc}`).
  - `attention.dense`: `video_rope` rotation mode and stateless fused QKV (`qkv_fused`) in `src/components/{attention.cc,rotation_reference.cc}`.
  - `unpatchify.spatial`: pure `Reshape` + `Permute` + `Cont` spatial unpatchify component (`src/components/{image_blocks.cc,defs.h,catalog.cc}`).
- **Prompt renderer & model helpers:**
  - `RenderMingImagePrompt` registered as `"ming_image_0_1"` (`src/chat/qwen.cc`) with enlarged `kImageFraming` bound.
  - `MingSchedulerSigmas` (static shift `6.0` FlowMatch Euler), `MingTimestepSinusoid`, `MingMllmPositions`, `ImageConnectorProfile`, and `ImageMlpProfile` (`src/model/image_pipeline.{h,cc}`).
  - `BindImageComponent` updated to admit `artifact.expert_arrays()` and stacked expert tensors (`src/model/image_pipeline.cc`).
- **Declarative 5-component mapping & importer:**
  - `MingImageMapping()` (`src/spec/mappings/ming_image.{h,cc}`, `src/spec/{spec.h,image_family.{h,cc},stage_recipe.h}`) covering all 5 components: `connector` (`qwen2` 1.5B, 28 layers, bidirectional), `mllm` (`bailingmm_moe_v2_lite`, 20 layers, 256 experts, dual router, hidden taps `[5, 12, 20]`), `mlp` (`MingConditionMlp`), `transformer` (6B 30-layer + 2-refiner DiT, 3-axis RoPE `32/48/48`), and `vae` (`AutoencoderKLQwenImage` 4-channel RGBA, reusing `QwenImageVaeMapping()`).
  - Multi-variant Ming archive reader & 256-expert per-expert stacking in `src/import/{reader.cc,archive_input.cc,image_pipeline.cc,stage_recipe.cc,writer.cc}` and `src/import/readers/{diffusers.{h,cc},safetensors.cc}`.
- **Runtime staged execution (`src/runtime/`, `src/engine/`):**
  - Generalized `ComponentImageGenerationBuild` from 3 to `mapping->components.size()` components, wired `engine::ExpertSlabsOf(..., 16)` + `expert_stride` for MoE image components, and added `ComponentMingImageRequest` / `ComponentMingImageGeometry` (8-stage pipeline: `mlp_query` → `mllm` → `mlp_pre` → `connector` → `mlp_post` → `transformer` × steps → `unpatchify` → `vae` → RGBA8) (`src/runtime/{component_image_build.{h,cc},component_admission.cc}`, `src/engine/staged_execution.cc`).
  - Honest HTTP `400` refusal for unsupported image edits (`supports_edits = false`) and non-divisible image dimensions.

## Provenance & Artifact IDs

- **Checkpoint:** `/mnt/llm/checkpoints/hf/inclusionAI/Ming-Image-0.1-Design@208087ada1486931692c1896f38d4cd16ff3df82`
- **Upstream companion repo:** `inclusionAI/Ming-Image@3515cd7b1e3049fc517eed7d35020251cd06519a`
- **Reference container:** `llmp-hf-reference:20261103` (PyTorch / diffusers / transformers, BF16, GB10)
- **Imported store (GB10):** `/mnt/llm/.llmp-m35-p7b-ming-store` (47 GB total)
- **Published composition (`MingImagePipeline`):** `be69bc1ce9c00c624bb9523e9bd330af1f79d33e54bbd75d3c2ecccda6e27a44`
  - `connector` (`qwen2`): `8b525246182caff08a837cbe2a38719696bf1dd31978868cb044c621d18cb553`
  - `mllm` (`bailingmm_moe_v2_lite`): `7a11abd2f18856085852fdb8928695b1ecf0c4fbc1e332ed4c45249fb51379ab`
  - `mlp` (`MingConditionMlp`): `31d086ea37444e6bfecda7e596c7ab52fa515e7e0289f54a1579f3b814524594`
  - `transformer` (`DiffusionTransformer`): `f55f712243440dfc876b5372ea34d2e12d0704bb6207d1533ee49e142615291b`
  - `vae` (`AutoencoderKLQwenImage`): `6d177d7b356456c2588c5ade4f5abedb8974e9a77bc09741dd8228c1a17b469e`
- **Target hardware:** `spark` (`spark-c4e2`, NVIDIA GB10, `sm_121`, Ubuntu 24.04.5, NVIDIA 580.178.04)

## Spark Jobs (`spark`, `--owner p7b-ming`, cwd `~/src/llmp-p7b-ming`)

| Job | Mode | Result | Purpose |
| --- | --- | --- | --- |
| `ming-ref-probe6` | `--gpu-functional` | `rc 0` | Independent upstream PyTorch/diffusers reference run (`"A small red cube on a white table"`, seed 42, 12 steps, CFG 1.0) dumping `init_latents_{512,1024}_f32.bin`, `cond{1,2}_f32.bin`, `ref_{512,1024}.{png,rgba8}` |
| `p7b-ming-import8` | `--shared` | `rc 0` | Full 50 GB 5-component native import publishing composition `be69bc1c…` into `/mnt/llm/.llmp-m35-p7b-ming-store` |
| `p7b-ming-rtbuild3` | `--shared` | `rc 0` | `spark-native` build of `llmp-runtime` and `engine_image_test` |
| `p7b-ming-gpubuild18` / `19` | `--shared` | `rc 0` | `spark-native` build of `ming_image_gpu_test` |
| `p7b-ming-qgate14` | `--gpu-functional --mem 65G` | `rc 0` | First end-to-end 50 GB GB10 run through `NodeBackend::GenerateImages` (512×512, 12 steps) + HTTP 400 edit/size refusals |
| `p7b-ming-qgate15` | `--gpu-functional --mem 65G` | `rc 1` (test PASS; post-test script path error) | `ming_image_gpu_test` passed (`[  PASSED  ] 1 test`: exact noise-injected `512²` & `1024²` + `NodeBackend::GenerateImages` + HTTP 400 refusals); post-test `prep_and_compare.py` exited `rc 1` (`IsADirectoryError` because `ImageInput::output` writes `image.rgba8` inside a directory); raw RGBA comparison and PNG inspection were then run cleanly on `llmp_{512,1024}_exact.png/image.rgba8` (`llmp_{512,1024}_exact_view.png`) |
| `p7b-ming-speed2` | `--gpu` (exclusive) | `rc 0` | Folded exclusive `--gpu` speed comparison: Arm A (native `llmp`, 1 cold + 2 warm at 512² and 1024²) vs Arm B (upstream PyTorch/diffusers, 1 cold + 2 warm at 512² and 1024²) |

## Real-Weight Quality Verification (`p7b-ming-qgate15`, GB10)

Prompt: `"A small red cube on a white table"`, 12 steps, CFG 1.0, exact initial noise from `ming-ref-probe6` (`init_latents_{512,1024}.bf16`) compared against upstream `ref_{512,1024}.rgba8`:

| Resolution | RGB PSNR (dB) | RGBA PSNR (dB) | RGB SSIM | RGB Cosine | RGB MAE | Alpha `[min, max]` (llmp vs ref) | Refusals & Serving |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `512×512` | `13.96` | `15.21` | `0.88929` | `0.976282` | `20.860` | `[253, 255]` vs `[251, 255]` | `NodeBackend::GenerateImages` PASS; edit & `500×500` return HTTP `400` |
| `1024×1024` (native) | `20.87` | `22.12` | `0.96510` | `0.995272` | `6.686` | `[253, 255]` vs `[253, 255]` | Bit-identical warm repeats (`4bd068f4…`) |

Visual inspection confirms both `512×512` and `1024×1024` produce a clean, photorealistic red cube on a white table with matching angle, lighting, and RGBA alpha channel (native `1024×1024` `22.12 dB` RGBA PSNR / `0.965` SSIM / `0.9953` cosine is in line with Qwen-Image-2.1's `23.06 dB` vs upstream `diffusers`).

## Exclusive `--gpu` Speed Comparison (`p7b-ming-speed2`, GB10)

Both arms ran back-to-back in a single exclusive `--gpu` job (`p7b-ming-speed2`, `rc 0`) on `spark` (GB10, 12 steps, 1 cold + 2 warm passes per resolution; native `llmp` resident footprint `46.82 GiB` weights + `0.41 GiB` workspace, `55.4 GiB` host delta):

| Resolution (12 steps) | Native `llmp` warm (s) | Upstream PyTorch warm (s) | Upstream breakdown (cond / denoise+VAE) | Latency Ratio (`llmp / ref`) | Status |
| --- | ---: | ---: | --- | ---: | --- |
| `512×512` | `6.213–6.240` (cold `6.394`) | `5.029–5.037` (cold `8.187`) | `0.246–0.248 s` / `4.784–4.789 s` | `1.237×` | Above D-142 `>= 1.000×` (open) |
| `1024×1024` | `24.551–24.567` (cold `24.814`) | `19.794–19.803` (cold `19.762`) | `0.248–0.249 s` / `19.545–19.555 s` | `1.240×` | Above D-142 `>= 1.000×` (open) |

**Diagnosis of the `1.24×` gap:** `llmp-runtime` reports `max_missing_numerical_qualifications: 38`, `max_primitive_fallbacks: 28`, `max_available_fast_fallbacks: 28` because `Ming-Image-0.1-Design` has not yet been added to `src/runtime/numerical_evidence.cc` (so the 30-layer DiT, 28-layer Qwen2 connector, and 20-layer MLLM fall back to F32 GEMMs instead of BF16 cuBLASLt/FA2). Qualifying those fast paths and adding multi-request batching (`n > 1`) are tracked as follow-up work before `approvals.cc` admission.

## Unit Tests & Hygiene

- `ir_test`: 72/72 passed (`p7b-ming-ut`).
- `spec_test` (including `Spec.MingImageMappingValidatesAndSynthesizes`): 60/60 passed.
- `components_test` (including `UnpatchifySpatialMatchesReference`, `FfnMoeDualRouterGroupTopKAndSpatial`, `unpatchify.spatial` catalog recipe): new Ming tests passed (2 pre-existing unrelated failures on base commit `7a3f67c7c`: `cache.kv_update v1` catalog entry and `ConvSpatialSupportsAsymmetricPadAndTemporalSum`).
- `ming_transformer_test`: 2/2 passed; `image_pipeline_test`: 25/25 passed; `engine_image_test --gtest_filter="*Ming*"`: 1/1 passed.
- `ming_image_gpu_test`: passed on GB10 (`p7b-ming-qgate14`, `p7b-ming-qgate15`, `p7b-ming-speed2`).
- `python3 tools/llmp_boundaries.py`: 0 problems.
- `python3 tools/llmp_headers.py`: 0 issues.
- `git diff --check`: clean.
