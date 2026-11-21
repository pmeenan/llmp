<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# NORMW-7: the 512² "per-step" regression was the VAE decoder's direct convolution

Plan item: Qwen-Image 512² per-step cost on the F32-norm artifacts (183 ms against about 160 ms on the
BF16-norm ones). Result: no denoiser step got slower. The F32 norm scales cost nothing per step. The 512²
loss against IMGB's second round came from the fixed cost: the VAE decoder's 32 x 32 convolutions ran
GGML's direct `conv2d_kernel`, at 46 ms a call and 0.46 s an image. Fixed in the shared capability rule.
Pre-registration: [prereg.json](prereg.json), amended once before any fix run (the 512² quality bound,
after review). Scripts: [step-cost.sh](step-cost.sh), [census.sh](census.sh), [grab.py](grab.py).

## The old artifacts

The BF16-norm text encoder and DiT were rebuilt with the importer of main `4fdb2bc7` (before NORMW-4;
`tools/refbuild` native on the workstation, from the NAS archive's `Qwen/Qwen-Image-2.1@790c9263`). They went
into a scratch store, not a shared one. Content `f7e28353...` / `eed59892...`, VAE `1c510319...` and
composition `c2185934...` match NORMW-4's record of the old artifacts exactly, so these are the old
artifacts byte for byte.

## Census and counters (`spark-b`, `--gpu`, 512² C1, 20 steps, warm passes)

Per step means (20-step wall - 4-step wall) / 16 ([step-cost.sh](step-cost.sh)).

| Binary | Artifacts | per step (3 rounds) | 20-step wall | PNG |
| --- | --- | --- | --- | --- |
| main `811dccda` | old BF16-norm | 183.9 / 182.0 / 183.1 ms | 4.36-4.39 s | `7b48d77d` |
| main `811dccda` | installed F32-norm | 182.9 / 183.2 / 183.7 ms | 4.35-4.38 s | `7b48d77d` |
| `928db059` (before NORMW-4/5) | old BF16-norm | 187.1 / 185.2 / 185.0 ms | 9.34-9.36 s (no tiled decode) | |

Same binary, the two artifact sets give one step cost and the same PNG. An nsys census
(`--cuda-graph-trace=node`, 10 steps, one cold and one warm pass) matches per kernel within 1%. The one
difference is the template instance of `FlashForwardBf16RowMajorKernel`: the `float` instance takes 201.7 ms
over 640 calls, the BF16 one 198.7 ms, about 0.15 ms a step. Before NORMW-4/5 the step cost the same too.
IMGB's figure of about 160 ms was inferred from its second-round 3.91 s at a fixed cost of 0.71 s. That
fixed cost belongs to the rebased binary. The second-round tree is gone, but its 3.91 s matches
183 ms x 20 plus about 0.25 s, with the decoder fully tiled.

The census shows where the 0.46 s goes. Each 512² decode runs 11 direct `conv2d_kernel` calls: the 64 to 1,152
`conv_in`, then 10 calls of 1,152 to 1,152 channels at 46 ms each. Qwen-Image-2.1's VAE
(`scale_factor_spatial` 16, `decoder_base_dim` 144, `dim_mult` up to 8) decodes a 512² image from a
32 x 32 latent. IMGB's GB10 rule (`AcceptsSpatialTiled`, `kernels/ggml/capabilities.cc`) admitted
the tiled convolution only from 64 x 64 pixels, so those calls stayed direct. At 1024² the same stage is
64 x 64 and was already tiled.

## Fix

The rule's pixel floor drops from 4,096 to 1,024 (32 x 32) on the GB10 for one image (Ci >= 64, Co >= 4 as
before). `GgmlSpatialTest.TiledDefaultQualification...` covers 32 x 32 (tiled) and 16 x 32 (direct). Only
`qwen_image_vae.cc` emits 3x3 stride-1 spatial convolutions at these sizes (review), and image waves
(`ne[3] > 1`) stay direct. The tiled kernel's numerics (BF16 KRSC weights and activations, F32
accumulation) are those the 1024² decoder already runs.

## Re-time (`spark-b`, `--gpu`, job `n7-fix`, main refbuild `811dccda` against the fix, 3 rounds alternated)

| Cell | main | fix | bound (prereg) | verdict |
| --- | --- | --- | --- | --- |
| 512² C1 20-step wall | 4.490 / 4.399 / 4.386 s | 3.952 / 4.038 / 3.967 s | fix <= 4.386 / 1.05 = 4.177 s | pass (1.11x by medians) |
| 512² C1 4-step wall | 1.445 / 1.443 / 1.438 s | 0.991 / 0.993 / 0.992 s | | fixed cost -0.45 s |
| 512² per step | 190.3 / 184.7 / 184.2 ms | 185.0 / 190.4 / 186.0 ms | fix <= 187.6 ms | **one round of three over (190.4)** |
| 1024² C1 20-step wall | 18.016 / 17.989 / 17.972 s | 17.980 / 18.003 / 17.980 s | fix <= 18.016 s | pass (PNG identical) |

The per-step bound misses in one fix round. Main's arm in the same job also has a 190 ms round, and the
change touches only the decoder. That excursion is the noise of the 20-minus-4 estimate, not a step cost.
It is recorded, not re-gated. 512² C1 is 0.2525 images/s by the median, against 0.2273 on main.

## Quality

Main's 512² image runs the changed convolutions through the direct F32 convolution, which is the exact
truth for the changed operation. Main's image is `7b48d77d...` and the fix's is `986e4e9f...` (prompt 0, seed
42, 20 steps, [grab.py](grab.py), job `n7-grab`). Measured with compare_image.py's metrics (RGB PSNR,
image-gguf luma SSIM): 58.53 dB and 0.99967. 8.3% of samples differ, by at most 9. The bound is 32 dB /
0.98 (prereg), so it passes. 1024² is bit-identical (PNG `7001511f...` in both arms, so the frozen pin
`80774112` stands; also run in `-L models`).

## Checks

Run on `spark-b` on the final tree, `811dccda` plus this change:
- Shared `-LE 'models|timing'` set: 5,161 passed. One skip is expected for this profile
  (`MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`) and 3 tests are disabled.
- `-L models -R 'Image|ImportPipeline'` (`n7-models2`): 7 passed, among them `ImageGenerationGpu` (frozen pin), `ImageGenerationServing`, `ImageTimestepGpuTest` and `ImageSpatialGpuTest`. `ImageWholeVaeGpuTest` failed on its pins, as expected: the 2 x 2 latent's 32 x 32 stages now take the tiled convolution. Its pool goes from 2 to 16 MiB and the selection counts direct plus tiled convolutions. It then passed with `ImageSpatialGpu` and `GgmlSpatial` (`n7-vae`, 19/19). `ImportPipelineModelsTest.QwenImageComponentsAreTheV1Imports` and `ImportSafetensorsModelsTest.ReadsQwenImagesTextEncoder` were skipped and did not run: the checkpoint is staged on `spark` only, and the change does not touch the importer.
- Workstation (native): `ggml_spatial_test` and `components_spatial_test`.
- Opus adversarial review: clean. Its doc and quality-bound findings are taken in this change.
