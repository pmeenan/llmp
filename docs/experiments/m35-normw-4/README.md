<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# NORMW-4/5: the image component planner widens `f32_read` parameters; `qk_attention` reads an F32 query weight; installed

Implements the open half of RE-088 (the importer change). NORMW-4's re-import failed the speed bound; NORMW-5 found
the cause (`fused.qk_attention` admitted a BF16 query weight only, [below](#normw-5-the-cause-a-bf16-only-query-weight-in-qk_attention-fixed)),
fixed it, and the re-imported artifacts are bit-identical to the old ones' pixels, no slower, and installed. Pre-registration, written before the new import was built, scored or timed:
[prereg.json](prereg.json). Scripts: [index_diff.py](index_diff.py), [image-speed.sh](image-speed.sh),
[image-quality.sh](image-quality.sh); `ident.sh`, `mkids.py`, `speed.sh` and `summarize.py` are NORMW-3's LLM tools,
kept for the LLM re-imports this slice did not do.

## What changed in the importer

`image_pipeline_detail::PlanComponent` (`src/import/image_pipeline.cc`) now runs `WidenUndeclaredParameters` over each
stage of the component's spec and, for every tensor whose roles all read it as F32 (`WeightRole::f32_read`: norm
scales), publishes a `CopyRoute::fold` route (`ScalarFold::kIdentity`, BF16 extent to F32); `writer.cc` builds
`PartRoutePlan::Fold` for it. `ImagePipelineBound` charges the pass's working set (`kWidenWorkBytes` a tensor).
Unit tests: `ImageFamilyTest` (a BF16 checkpoint widens its norms, kernels and biases stay) and `ImportWriterTest`.

## Re-import, not installed (`Qwen/Qwen-Image-2.1@790c9263`, job `n4-imp2`, rc 0, new build on `spark`)

[index_diff.py](index_diff.py), old shared store against the new store; stable IDs unchanged:

| Component | stable ID | resources | differ | content old -> new |
| --- | --- | --- | --- | --- |
| text encoder (qwen3_vl) | `1e75f4c7...` | 397 | 144 bf16 -> f32: input/post-attention layernorm 36 + 36 (8,192 -> 16,384 B), q/k norm 36 + 36 (256 -> 512 B) | `f7e28353...` -> `76866760...` |
| DiT | `4c08e5f9...` | 297 | 65 bf16 -> f32: `attn.norm_q`/`norm_k` 32 + 32, `txt_in.text_norm` 1 | `eed59892...` -> `75427940...` |
| VAE | `9489c58e...` | 128 | 0 | `1c510319...` both |
| composition | `b237b421...` | | spec and manifest byte-identical (it names stable IDs) | `c2185934...` both |

Exactly the predicted 144 and 65; nothing else differs. The Q4_K_M composition `be472ce6` names the same text encoder
and VAE; its DiT `a9bce5c4` is a separate import (GGUF source, not re-imported here).

## Quality

The prereg's claim (bit-identical pixels) did **not** hold. `ImageGenerationGpu.PublishedCompositionMatchesFrozenPixels`
(1,024^2, 40 steps, one build, `spark`, job `n4-id3`): old store passes, RGBA8 sha256 `80774112...` (the pin);
new store fails only the pin: `c4508772...`. Likely cause (not isolated per kernel): the norm kernels read the scale as F32 now where they converted the BF16 scale
per step, so their rounding order differs; 18.4% of RGB samples differ, old-vs-new 47.6 dB, max abs 71.

The prereg's `if_not_identical` rule applies: the independent comparator
(`m35-component-numerics/compare_image.py`, floors 32 dB / 0.98 SSIM, the retained diffusers `ref1` receipt
`fdf34f49...`; exports by `OrdinaryServerConsumesInstalledSourceAndRequests` with
`LLMP_IMAGE_SERVICE_UPSTREAM_QUALITY=1`, job `n4-q1`):

| Arm | RGBA8 sha256 | PSNR (dB) | luma SSIM |
| --- | --- | ---: | ---: |
| old | `80774112...` | 39.4648 | 0.994081 |
| new | `c4508772...` | 41.6958 | 0.995284 |

Both pass, and the new image is closer to the reference on both axes: the quality gate is met (rule 11, closer to
truth passes). The frozen pin would move to `c4508772...`; it stays `80774112...` because the artifacts were not
installed. The comparator ran on the workstation (numpy and Pillow in a scratch venv; the Sparks have neither);
`image-quality.sh` prints that failure on the Spark and its exports are what was compared.

## Speed: fails, the artifacts were not installed

[image-speed.sh](image-speed.sh) (`ImageGenerationGpu.PublishedCompositionMatchesFrozenPixels` wall time: load, text
encode, 40 DiT steps, VAE; the test binary run directly since ctest's `unit.ImageGenerationGpu` entry runs the whole
suite; arms alternated, page cache of the arms' files dropped per arm, `spark` under `--gpu`; jobs `n4-sp`, then
`n4-sp2` with the order flipped because the old range was 4.5% of its median):

| Round set | old s | new s |
| --- | --- | --- |
| n4-sp | 43.81 / 42.97 / 44.97 | 48.40 / 49.61 / 51.12 |
| n4-sp2 (flipped) | 42.72 / 44.68 / 44.69 | 51.26 / 50.37 / 50.32 |

Bound (prereg): each new time <= old max + old range = 44.97 + 2.00 = 46.97 s. All six new times exceed it; medians
44.4 s (old, six runs) vs 50.3 s (new): 1.13x slower, outside D-085's 1.10x as well. The new arm's runs repeat
(spread 1.0-2.7 s). Decision tree: identical? no; speed outside bound after the one flipped rerun: do not replace, record.
The new arm "FAIL"s only the frozen-pin assertion after generating (the pin is the old image's hash), which does not
affect the timing.

Open: why an F32 scale is slower (about 5-6 s over 40 DiT steps plus text encode). The artifacts differ only in those
209 resources (`index_diff.py`; file sizes equal otherwise), so a per-step cost: a norm path that fuses or hoists the
BF16 scale's convert (`NormScale` in `components/defs.h` converts a BF16 scale to F32 in graph storage; an F32 scale
skips it) and loses it for F32 is the first suspect. Next step is an nsys kernel diff of one DiT step, old arm against
new (RE-086's method), then fix the component or plan pattern once for every F32-norm model; until then a fresh
Qwen-Image import with this importer produces the slower artifacts, and the shared stores keep the old ones.



## NORMW-5: the cause, a BF16-only query weight in `qk_attention` (fixed)

Census first (nsys `cuda_gpu_kern_sum` of the whole frozen-pixel test, one NORMW-4 build, old store against new,
`spark-b`, `--gpu-functional`, job `n5-census-b`; GPU kernel time 38.45 s old against 44.58 s new). The products, GLU,
modulation and VAE kernels match within 1%; the difference is the DiT attention, 32 layers x 40 steps = 1,280 calls:

| Kernel (calls) | old | new |
| --- | --- | --- |
| `FlashForwardBf16RowMajorKernel<2,1,1>` (`llmp.image.qk_attention`) | 4.92 s (1,280) | 0 |
| `FlashForwardF16Kernel<2,0,0>` (the primitive attention) | 0 | 4.96 s (1,280) |
| `PackAttentionKvContigKernel`, `PackAttentionMaskKernel` | 0 | 1.30 s + 0.56 s |
| `Copy3dContigDim0Kernel` (head transposes) | 0.0003 s | 1.79 s (2,668) |
| `RmsNormMulRope3dKernel` (q's norm now outside the attention) | 0.41 s (1,352) | 1.74 s (2,632) |
| `Bf16Kernel` (F32 to BF16 converts) | 0.0005 s | 0.61 s (1,430) |
| nvjet BF16 products, BF16 out (`tst`) / F32 out (`tss`) | 21.9 s (7,680) / 0 | 14.9 s (3,840) / 7.5 s (3,840) |

`planner/pattern.cc` `QkAttentionMatch` passes the query's sectioned-norm weight (`rms_norm_mul_rope_sections`'
source 1) to `fused.qk_attention`. With a BF16 checkpoint norm that source is the BF16 leaf (the sections match
absorbs `NormScale`'s widening convert); with an importer-widened norm it is an F32 leaf. The kernel's capability
rule (`kernels/ggml/capabilities.cc` `kQkAttentionRules` operand 1) and check (`llmp_ops.cc` `CheckQkAttention`)
admitted BF16 only, so the whole match failed and the DiT fell back to the primitive attention, F32 Q/K product
outputs and their transposes. Fix (generic, any F32 scale): the rule admits F32 or BF16, and
`FlashForwardBf16RowMajorKernel` reads its query weight through `WeightPair` for either type (`WeightT`
template); no other image or LLM kernel's norm-weight operand is BF16-only (capability rule scan). Tests:
`ImageOpsGpu.QkAttentionMatchesItsDecomposition` covers an F32 weight, and
`ImageFusionGpu.TransferWithF32NormScalesMatchesTheOracle` builds the DiT flow with the importer's 65 F32 norms and
requires `llmp.image.qk_attention` in its plan.

Speed bound (written before the re-time): the frozen-pixel test's wall time, old and new stores, one build with the
fix, 3 rounds each, arms alternated, `--gpu`; every new time <= old max + old range of the same job.

Re-time with the fix (job `n5-sp`, `spark`, `--gpu`, [image-speed.sh](image-speed.sh), 3 rounds, arms alternated,
new first in rounds 1 and 3):

| Arm | s | median |
| --- | --- | --- |
| old | 46.28 / 43.44 / 44.13 | 44.13 |
| new | 44.54 / 42.68 / 42.84 | 42.84 |

Bound 46.28 + 2.84 = 49.13 s: all three new times pass (new 0.97x old's median). Pixels: both arms
`80774112...`, the frozen pin, bit-identical: the widened scales hold the BF16 values exactly and every kernel
reads them the same way, so the prereg's identity claim holds once the fast path is kept. NORMW-4's `c4508772...`
(41.70 dB) was the primitive-attention fallback's rounding, not the widening's; the pin and its 39.46 dB / 0.99408
score stand. No LLM path shares the touched code (`llmp.image.qk_attention` is the image DiT's alone), so no LLM
decode check was run.

Installed (2026-11-21, job `n5-swap`, `spark` and `spark-b`): the shared stores' text encoder `1e75f4c7...` and DiT
`4c08e5f9...` directories were replaced by the new imports (content `76866760...`, `75427940...`; stable IDs,
composition and VAE unchanged); the old copies were removed.

Pins that named the old BF16-norm artifacts, updated with the install: the two components' approval inventories
(`src/runtime/approvals.cc`: text encoder `11829262...` -> `429cc4d6...`, DiT `984e1dd5...` -> `65a615a8...`; stored
specs, composition and family spec unchanged), `ImageGenerationGpu`'s index digests and sizes (text encoder
`d26a01d5...`/610,814 -> `f1511280...`/610,850 B, DiT `d47e6627...`/543,282 -> `878296a2...`/543,251 B),
`ImageTimestepGpuTest`'s DiT index size, q/k norm bytes (256 -> 512) and whole-flow source bytes (+24,576), and its
source-format checks (F32 for the widened norm scales). `ImportPipelineModelsTest.QwenImageComponentsAreTheV1Imports`
now expects a fold route's planned F32 format and compares its values with the source's widened exactly
(`SameWidenedBytes`). `ApprovalsModels` reports each image component's inventory mismatch by name and continues past
an artifact the store lacks rather than stopping.

Checks on the final tree (main `8500dcf9` plus this change): boundaries clean; `ImageOpsGpu.QkAttention*` and
`ImageFusionGpu.Transfer*` (7, the new F32-norm flow included) on `spark`; `-L models -R
'ImportPipelineModelsTest|Image'` 10/10 on `spark` (`n5-m3`); `ApprovalsModels` on both Sparks: the Qwen-Image
pipeline and components admitted on both, the only failures artifacts a store lacks (`spark`: `017caadc`, `95ca772e`,
`9f2cbb61`; `spark-b`: `1ec9e596`, `bd9085cb`, `d1d8b9d5`).

## Latent notes found on the way

- `PlanComponent` runs the widening once per stage of the spec (`for stage in spec.stages`) and appends each
  stage's result; a tensor a second stage binds under a different role is judged by that stage alone, so a tensor read as
  F32 in one stage and as BF16 in another could widen. No current image spec has one; role reading is per stage, not
  across stages. Worth a guard if a multi-stage spec shares a parameter.
- `f32_read` means "read as F32 only" (norm scales): the new comments on `CopyRoute::fold` and in
  `parameter_folds.h` say so; a kernel or bias role that accepts BF16 keeps the source encoding.
- `PlanComponent`'s other call sites, `decision_pipeline.cc` (the decision head) among them, plan a component without
  `ImagePipelineBound` funding the widening pass (`kWidenWorkBytes` a tensor); the pass's working set there is small
  (one assembly a tensor) but unaccounted.
- `txt_in.text_norm` carries `norm_zero_centered` in the Qwen-Image mapping; the widening copies values exactly, the
  `+1` stays the kernel's, so it is unaffected (index diff: 8,192 -> 16,384 B, content only).
- `Exl3SelectedTest.CapturedDecodeCallsReplayEqualToEagerAndLeaveTheLockAreaZero` hung in the shared set when it ran
  beside other GPU jobs (jobs `n4-all`, `n4-exl`); not this slice's code (no EXL3 or src/runtime change); not
  investigated here.
