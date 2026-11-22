<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Slice P7a — Qwen-Image-2.1 Edits (`/v1/images/edits` and `/sdapi/v1/img2img`)

## Summary

Slice **P7a** wires `/v1/images/edits` and `/sdapi/v1/img2img` end-to-end through `NodeBackend`, `EngineImage`, `ComponentImageServingBuild`, and the shared component / spatial-IR skeleton for **Qwen-Image-2.1** (`Qwen/Qwen-Image-2.1@790c92633540aa0cb11d9abf19eb46d861714758`).

Upstream `diffusers` `QwenImage21Pipeline` performs image editing by encoding each reference image through **both** the Qwen3-VL vision tower (`model.visual.*`: 27 ViT layers, 2×2 patch merger, and DeepStack mergers at layers 8, 16, 24 injected into text decoder layers 0..2 with 4-section interleaved M-RoPE) and the `AutoencoderKLQwenImage21` VAE encoder (`encoder.*` + `quant_conv.*` with `QwenImage21AvgDown3D` residual downsampling and asymmetric right/bottom zero-padding), then interleaving condition latents into the denoiser prefix with a block-causal attention mask and 3-axis RoPE.

All five stages run natively over the shared component graph IR with zero per-family execution forks and zero new CUDA kernels:

- **Shared components**:
  - `conv.spatial`: added `pad_right`, `pad_bottom` (asymmetric padding) and `temporal_sum` (summing all temporal taps of 5-D kernels in F32 for HF `model.visual.patch_embed.proj.weight`).
  - `residual.downsample` v1: pure-IR dual of `residual.upsample` implementing `QwenImage21AvgDown3D` at $T=1$ + residual add; added to `CatalogSpatialRecipes()`.
  - `attention.dense`: enabled 4-section interleaved M-RoPE (`rope_sections`, `kInterleavedMulti`) in stateless spatial attention; allowed `kQsaPrepName` / `kQsaPrepStreamingName` in stateless GGML lowering (`src/kernels/ggml/lower.cc`).
- **Importer & specs**:
  - `llmp import` on `Qwen-Image-2.1` now retains the 351 `model.visual.*` tensors in `text_encoder` and the 98 `encoder.*` + `quant_conv.*` tensors in `vae` (ignoring only `encoder.down_blocks.{layer}.downsampler.time_conv.{weight,bias}`) when present in the checkpoint.
  - Legacy T2I-only compositions remain 100% compatible (`supports_edits() == false`) and honestly refuse edit requests with HTTP 400 (`image_edit_unsupported`).
- **Serving & honest refusals (AGENTS.md rule 11 / D-128)**:
  - `mask` inpainting is not supported by `QwenImage21Pipeline` and is honestly refused with HTTP 400 (`unsupported_mask`).
  - More than 10 reference images is refused with HTTP 400.
  - Request cancellation returns HTTP 499.
  - `/sdapi/v1/img2img` records `denoising_strength != 1.0` in `ignored` (matching `cfg_scale`) so standard SD WebUI clients work unmodified.

## Provenance

- **Checkpoint**: `/mnt/llm/checkpoints/hf/Qwen/Qwen-Image-2.1@790c92633540aa0cb11d9abf19eb46d861714758`
- **Re-imported edit-capable composition** (on `spark-b`, store `~/.local/share/llmp/m35-p7a/store`):
  `b237b42197445375beb0fa6d863231b9d48eeb4041646080bbc84061d847c727`
- **Upstream reference oracle**: `diffusers` `8b3c707e` (`QwenImage21Pipeline`, PyTorch `2.14.0+cu130`, BF16 on GPU) in container `llmp-image-reference:20260922` (`sha256:700d6668…`) on `spark` (`spark-c4e2`).
- **Target hardware**:
  - `spark-b` (`spark-56f5`, NVIDIA GB10, `sm_121`, Ubuntu 24.04.5, NVIDIA 580.178.04)
  - `spark` (`spark-c4e2`, NVIDIA GB10, `sm_121`, upstream `diffusers` reference)
  - Workstation (`x86-64`, Ubuntu 26.04.1, RTX 3080 Ti `sm_86`, CPU unit tests + discrete GPU catalog tests)

## Spark Jobs

| Job | Host | Mode | Result | Purpose |
| --- | --- | --- | --- | --- |
| `p7a-ref` | `spark` | `--gpu-functional --mem 48G` | `rc 0` | Upstream `diffusers` `QwenImage21Pipeline` 256×256 edit reference (`infer_s = 5.638s`) |
| `p7a-build3` | `spark-b` | `--shared` | `rc 0` | `spark-native` build (`llmp`, `image_serving_gpu_test`, `qwen_image_test`, `components_catalog_gpu_test`) + initial import publishing `b237b421…` (with 351 vision-tower + 98 VAE-encoder tensors) |
| `p7a-import2` | `spark-b` | `--shared` | `rc 0` | Rebuilt `llmp` and verified `b237b421…` in `~/.local/share/llmp/m35-p7a/store` |
| `p7a-gpu` | `spark-b` | `--gpu-functional --mem 64G` | `rc 1` (stage 2 check) | Passed `components_catalog_gpu_test` (`EveryCatalogComponentAndFormatMatchesCpuReferenceOnGpu`) on GB10 + T2I serving tests; surfaced `attention.dense` stateless `rope_sections` check |
| `p7a-build7` | `spark-b` | `--shared` | `rc 0` | Final `spark-native` build of `image_serving_gpu_test` |
| `p7a-gpu5` | `spark-b` | `--gpu-functional --mem 64G` | `rc 1` (step 2 env) | **3/3 `ImageGenerationServing` tests PASSED** on re-imported edit store (2 T2I tests + `EditRequestRunsOnRealWeightsAndHonorsRefusals` in `8.857 s`, 5 CUDA graphs captured, reproducible across two runs, mask 400 refusal + cancel 499 verified); step 2 lacked `LLMP_TEST_DATA` |
| `p7a-legacy` | `spark-b` | `--gpu-functional --mem 48G` | `rc 0` | **1/1 PASSED**: legacy T2I-only store (`selfart-v1-artifacts`) honestly refuses edit requests with HTTP 400 `image_edit_unsupported` |

## Upstream `diffusers` Comparison (Real Weights)

Fixture: 256×256 RGB image with a centered 128×128 red square (`[220, 30, 30]`) on a pale background (`[240, 240, 240]`), prompt `"Change the red square to blue, preserve the pale background."`, `width=256`, `height=256`, `num_inference_steps=4`, `seed=42`, `true_cfg_scale=1.0`.

> Note: llmpalooza uses its own deterministic PRNG for `seed=42` rather than PyTorch's CUDA Philox generator (`docs/experiments/qwen-image-native/README.md`), so the two runs start from independent Gaussian noise while sharing identical conditioning inputs.

| Metric | llmpalooza (`p7a-gpu5`) | Upstream `diffusers` (`p7a-ref`) |
| --- | --- | --- |
| Output dimensions | 256×256 RGB | 256×256 RGB |
| RGB pixels SHA-256 | `9727d1b8b36e14ed029c0261d1bcc924b8553011f0e97db8185237f61dae29c2` | `40fe5bdca3904501136fc236fd041252742f94936187e54799169136a73a06a1` |
| Central square `[64:192, 64:192]` RGB mean | `[3.68, 92.11, 254.94]` | `[0.10, 112.76, 254.96]` |
| Pale background RGB mean | `[243.26, 243.00, 244.27]` | `[241.39, 243.11, 245.84]` |
| Cross-engine PSNR (different initial noise) | `23.057 dB` | — |
| Cross-engine mean abs RGB diff | `5.2904 / 255` (2.07%) | — |
| Reproducibility (2 back-to-back runs, same seed) | Bit-identical PNG | — |
| GPU test wall time (2 edit runs + mask 400 + cancel 499) | `8.857 s` (5 plans, 5 CUDA graphs) | `5.638 s` (1 run, excluding 340.7 s load) |

## Verification Summary

- **Workstation CPU (`cpu` preset, under `hostlock shared`)**:
  `ctest -R "QwenImage|Components|EngineImage|ImagePipeline|ImageFamily|ImageStage|ImportWriter|ApiTest|MediaApi|ServerTest|SpecTest" --no-tests=error` — **361/361 executed tests passed** (2 skipped: `unit.QwenImage.InstalledComponentsBind` and `unit.ImageFamily.ThePublishedPipelineIsAdmitted`, which require Spark v1 store artifacts).
- **Workstation discrete GPU (`native` preset, RTX 3080 Ti `sm_86`, under `hostlock shared`)**:
  `components_catalog_gpu_test` — **5/5 tests passed** (including `EveryCatalogComponentAndFormatMatchesCpuReferenceOnGpu` covering `residual.downsample` v1).
- **Spark GB10 (`spark-native` preset, `spark-b`)**:
  - `components_catalog_gpu_test --gtest_filter="ComponentsCatalogGpuTest.EveryCatalogComponentAndFormatMatchesCpuReferenceOnGpu"` — **1/1 passed** (`p7a-gpu`).
  - `image_serving_gpu_test` on re-imported edit store — **3/3 passed** (`p7a-gpu5`).
  - `image_serving_gpu_test --gtest_filter="*EditRequest*"` on legacy T2I-only store — **1/1 passed** (`p7a-legacy`).
- **Lint & hygiene**:
  - `python3 tools/llmp_headers.py`: pass (0 issues).
  - `python3 tools/llmp_boundaries.py`: pass (0 problems).
  - `git diff --check`: pass (clean).
