<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Qwen-Image pixel requalification, 2026-11-09

GGML v0.9.0's changed image pixels pass the existing independent diffusers
quality gate. Refresh the frozen pixel identity after that qualification;
keep the production kernels and the quality thresholds unchanged.

## Failure and arithmetic scope

The OS-update requalification found that
`ImageGenerationGpu.PublishedCompositionMatchesFrozenPixels` passed on
`e8fd6389` and failed on `3b58f28c`, on the same Spark/kernel/driver. Its
old pin was `a050b87a87f96ac26f327ade364fff11ba05bff9f4d4e3b58e2cb4644f3b3d9f`;
the update produced
`807741126681feaa316202ecc031b03a40c65f4691225e0af745d919c362514b`.
The GGML update had not requalified this frozen fixture.

Source inspection identifies an applicable arithmetic change, rather than an
invariant that requires restoring the old bytes: GGML's `rms_norm_f32_dispatch`
now selects float4 accumulation for aligned, multiple-of-four rows, replacing
scalar-column accumulation. The shared fused norms likewise use
`src/kernels/ggml/rms_norm_order.cuh` to reproduce that new order. Qwen-Image's
mapping uses shared `norm.rms` for `txt_in.text_norm`, Q/K RMS norms in its
flow attention, and shared transformer components for the text encoder.
These operations therefore consume the updated arithmetic. This inspection
does **not** isolate every changed primitive's contribution to the final
image; no claim that RMS normalization alone accounts for every changed
pixel is needed or made. The independent complete-image gate below decides
whether to accept the resulting pixels.

## Independent oracle and unchanged bounds

Use the retained diffusers reference under
`~/.local/share/llmp/references/qwen-image-2.1/native/ref1` on `spark`:
receipt SHA-256
`fdf34f49865f4eadc86baf0f9f94d4a498377ac7ae1d8f8eb0c5843c11564edd`.
The existing `docs/experiments/m35-component-numerics/compare_image.py`
verifies the reference image against that receipt, compares completed native
RGBA8 output over RGB8, and uses the existing Gaussian luma SSIM. Its
registered floors remain **32 dB PSNR and 0.98 SSIM**. No reference files,
comparator code, thresholds, request inputs, or production code changed.

The ordinary installed-source Server adapter executes the published BF16
composition `2170db12…`, imported from
`Qwen/Qwen-Image-2.1@790c9263`, with the retained reference prompt and initial
noise, 1,024 × 1,024 pixels and 40 steps. Two separate processes run
`ImageGenerationGpu.OrdinaryServerConsumesInstalledSourceAndRequests` with
`LLMP_IMAGE_SERVICE_UPSTREAM_QUALITY=1` and explicit output directories.
Each initially fails **only** its assertion against the old frozen pixel
identity, after completing and exporting the real image. Each output is then
judged by the unchanged independent comparator.

| Output | RGBA8 SHA-256 | PSNR (dB) | Luma SSIM | Gate |
| --- | --- | ---: | ---: | --- |
| Previous G1b pin (historical qualification) | `a050b87a…` | 37.12 | 0.98872 | pass |
| v0.9.0, process 1 | `80774112…` | 39.46478114664376 | 0.9940806013674066 | pass |
| v0.9.0, process 2 | `80774112…` | 39.46478114664376 | 0.9940806013674066 | pass |

The two exports are byte-identical (`cmp`). Their full SHA-256 is the exact
new identity reported by the original frozen-generation failure, linking the
ordinary production export to that test's pixel pin. The historical G1b
metrics are retained as previously recorded, rather than presented as a new
same-host A/B run. This is one fixed request's numerical requalification;
it makes no broader image-quality or performance claim.

## Build and validation provenance

Host `spark` (`spark-c4e2`), GB10, kernel `7.0.0-1025-nvidia`, driver
`580.178.04`, SDK `aarch64-8486b6bf58a61039`, `spark-native --locked`.
Fresh sources copied with checksum comparison from the isolated
`codex/d3a-image-fix` worktree based on `3b58f28c`; the remote copy excludes
`.git`, `.env`, and build outputs. The build receipt therefore correctly
reports no Git origin. Its source lock SHA-256 is
`954cbd9e68720ad4685e9b952f004c026e925b260c86f722b1428759cf58d313`;
prepared GGML tree `6841aebb5a0e95bd48d5e4489b1c6af60d95812382f5fe8ed24c2d97449d348c`.

The fresh `image_generation_gpu_test` target builds successfully in the
shared supervised job `d3a-image-build` (260 seconds). Binary SHA-256:
`9ee2a3fa387eaf514c60316ff19f7617999b493792f4257fc4d32b22dc8311d4`.
Build-receipt SHA-256:
`d2eea04664e307799964a37f57f8dde4fc8fa40ccefc4e82c1f143cbb2a7fff3`.
The exclusive `d3a-image-quality` job performs both exports, both passing
independent comparisons, and the exact-repeat check. After updating only
the frozen fixture, `d3a-image-final` reruns the original frozen-generation
test and the ordinary-server quality test with recording unset: **2/2 pass**,
no skips (84.952 seconds). The final ordinary-server export has the same
`80774112…` identity as both qualification exports.

Raw logs, XML, comparison outputs and RGBA8 exports are temporary evidence:
`spark:~/scratch/d3a-image-fix/`; supervised logs and receipts are under
`spark:~/.local/share/llmp/jobs/d3a-image-{build,quality,final}/`.
The isolated source/build is `spark:~/src/llmp-wt/d3a-image-fix/`.
These paths are for review and cleanup, not dependencies of this aggregate
report. The retained diffusers reference and published artifact store remain
standing inputs.
