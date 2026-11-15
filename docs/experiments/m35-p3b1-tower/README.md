<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 P3b-1b: Qwen3-VL's vision tower on Qwen3.8-27B

Slice P3b-1's second part: Qwen3.8-27B's `qwen3vl_merger` mmproj imported
by the clip mapping into shared components and served with the text model
as one vision LLM, each image's rows placed by the merged grid the tower
outputs ([P3b-1a](../m35-p3b1-mrope/README.md) placed them). The
components and the topology are described in
[engine-components.md, "Vision encoders"](../../engine-components.md#vision-encoders).

## Inputs and pins

| Item | Identity |
| --- | --- |
| Checkpoint | `ggml-org/Qwen3.8-27B-GGUF@71bc7b627595dc8a91039addd9c791ae548d6747`: `mmproj-Qwen3.8-27B-BF16.gguf` (the tower: 27 blocks of 1,152, 16 heads, patch 16, merge 2, output 5,120, no DeepStack layers) and `Qwen3.8-27B-Q4_K_M.gguf`, from the archive |
| Tower artifact | `llmp import` of the mmproj (clip mapping, v1): `b397dd9ebd751ebe8877319f0276e508d217aa227922e01ffd01570e4a868a4d` (published v1 `qwen38-vision` on spark and spark-b; approval `qwen3.8-27b-vision-bf16`) |
| Tower inputs | [`inputs/`](inputs/): `shapes-a.png` (448 x 320), `photo-a.png` (640 x 480), `tall-a.png` (288 x 672) and `wide-a.png` (896 x 480, 56 patches across: the 48 x 48 table resized up), crops of P3a's committed inputs to the 32-pixel cell ([`qwen_tower_inputs.py`](../../../tools/reference/qwen_tower_inputs.py), Pillow 12.1.1; `inputs.json`), which mtmd's fit copies unchanged, so both towers encode the same pixels |
| Reference | `llmp-llamacpp-reference:20261103` (`sha256:026eefe0…`), llama.cpp v0.6.0 `d8123504`: `llamacpp_mtmd_mrope` without a prompt (encode only) through [`qwen_mrope_golden.sh`](../../../tools/reference/qwen_mrope_golden.sh) `encode`, `pack-tower` and `encoder-variance` |

## Registered before the first native run

[prereg.json](prereg.json) (SHA-256
`006dbc96b01d26f145efd8285edfe15ca65b9b23c6291053e673a42fc82829df`) was
written before mtmd's encoder spread was measured and before any native run
of the tower; it names the gate, the bounds rule and the **discriminating
control**: the same imported tower rotating by Gemma 4's 2D layout
(`rope.spatial` `layout` `halves`) in place of GGML's VISION sections, which
must fall outside the bounds on every image. [bounds.json](bounds.json)
(SHA-256 `8fbe38a02b1b9d67e9d9482b6c372f295f17941318c3ea468ce6995779e9641a`)
was then written from mtmd's spread alone (`vision_mtmd_golden.py
encoder-bounds`, factor 2). The test prints both hashes first.

## The reference's own spread

Job `p3b1b-ref2` on `spark`: five encodes of the four inputs against the
default geometry (`gpu-auto`: encoder flash attention auto, the tower on
the GPU), [variance/qwen38-encoder.json](variance/qwen38-encoder.json).
Flash attention on and a repeat are bit-equal to it; flash attention off
and the CPU differ:

| Image (rows) | flash off: rel RMS / least cosine | CPU: rel RMS / least cosine | bound: max rel RMS / min cosine |
| --- | --- | --- | --- |
| shapes-a (140, 14 x 10) | 0.00835 / 0.99973 | 0.00903 / 0.99954 | 0.0181 / 0.99908 |
| photo-a (300, 20 x 15) | 0.01759 / 0.99743 | 0.01683 / 0.99567 | 0.0352 / 0.99134 |
| tall-a (189, 9 x 21) | 0.02821 / 0.98902 | 0.02353 / 0.99817 | 0.0564 / 0.97804 |
| wide-a (420, 28 x 15) | 0.05532 / 0.92267 | 0.04972 / 0.91661 | 0.1106 / 0.83322 |

mtmd's own spread grows with the image (the wide image's 56 patches across
resize the 48 x 48 table up; its least row cosine across mtmd's geometries
is 0.917). Every run's chunk layout records `non_causal: false` (mtmd
decodes qwen3vl's rows causally) and each image's grid in cells (14 x 10,
20 x 15, 9 x 21, 28 x 15). The golden (`pack-tower`, 21 MB) is held on both
Sparks at `LLMP_TEST_MODELS/references/m35-p3b1b/m35-p3b1-tower/golden/`
beside its committed [provenance](golden/provenance.json), which the test
requires to match.

## The tower gate

Job `p3b1b-tower1` on `spark-b` (GB10; this slice's tree, uncommitted, base
`4251451f`): the mmproj imported (334 tensors, BF16 as stored), its stored
stage run alone through the composite runner's typed half on each image's
own geometry (`vision_qwen_gpu_test` `QwenTowerGpu.TowerMatchesMtmdsEncoderRows`).
Rerun on the re-imported, published `b397dd9e…` (the 2,304-cell bound;
job `p3b1b-native3`, with the paired kernels now summed in F32): every
number below unchanged.

| Image | native vs mtmd: rel RMS / least cosine / max \|Δ\| | control (rope halves): rel RMS / least cosine | verdict |
| --- | --- | --- | --- |
| shapes-a | 0.00861 / 0.99935 / 1.41 | 0.712 / 0.759 | pass; control outside |
| photo-a | 0.01689 / 0.99606 / 4.10 | 0.572 / 0.773 | pass; control outside |
| tall-a | 0.02565 / 0.99539 / 8.44 | 0.585 / 0.785 | pass; control outside |
| wide-a | 0.04640 / 0.89391 / 29.8 | 0.563 / 0.769 | pass; control outside |

The native tower sits where mtmd's own other geometries sit: its relative
RMS is 0.42 to 0.48 of each image's bound, and its least-cosine gap
(1 − cosine) 0.21 (tall-a), 0.45 (photo-a), 0.64 (wide-a) and 0.71
(shapes-a) of the bound's gap, so the cosine bounds are the closer ones;
and the wrong-but-plausible rotation is outside every bound by
an order of magnitude in relative RMS: the gate discriminates the rotation
layout on each image. It was registered as the only control; subtler
wrong arms (the table resized without aligned corners, the merge's block
order) were not run, and a crude-against-subtle comparison is therefore
not claimed. Each image's grid from the stage's shapes
(`EncoderGridOf`) is its size in cells, as mtmd's chunks record.

### Reported controls (after the gate; not gating)

Added at review (job `p3b1b-native2` on `spark-b`, the same bounds), to
see whether the gate catches subtler wrong arms:

| Image | half-pixel table resize (`corners` `half_pixel`): rel RMS / least cosine | merge order transposed (`order` `column`): rel RMS / least cosine |
| --- | --- | --- |
| shapes-a | 0.238 / 0.802, outside | 0.223 / 0.903, outside |
| photo-a | 0.115 / 0.836, outside | 0.160 / 0.902, outside |
| tall-a | 0.216 / 0.829, outside | 0.164 / 0.921, outside |
| wide-a | **0.104 / 0.875, within** | 0.170 / 0.894, outside (relative RMS) |

The transposed merge order is outside the bounds on every image. The
half-pixel resize is outside on three images but **within the bounds on
wide-a**, whose bound is the loosest (mtmd's own spread there is largest):
on that image alone the gate does not discriminate the corner convention.
That the tower resizes with aligned corners, as mtmd does, rests there on
the three other images and on the components' CPU reference test
(`vision_blocks_test`, both conventions against their scalar formulas).

## The largest images (the GB10's fit)

`QwenTowerGpu.TheLargestImagesEncode` (job `p3b1b-native2`) encodes square
synthetic images through the tower alone, from mtmd's limit down (each run
twice; the second time below):

| Image | cells / patches | result |
| --- | --- | --- |
| 2048 x 2048 | 4,096 / 16,384 | refused at planning: a `mul_mat` beyond the implementation's indexing |
| 1792 x 1792 | 3,136 / 12,544 | refused the same way |
| 1536 x 1536 | 2,304 / 9,216 | 4.76 s |
| 1408 x 1408 | 1,936 / 7,744 | 3.52 s |
| 1280 x 1280 | 1,600 / 6,400 | 2.51 s |
| 1152 x 1152 | 1,296 / 5,184 | 1.71 s |
| 1024 x 1024 | 1,024 / 4,096 | 1.09 s |

The refusal is GGML's `mul_mat` validation (`kernels/ggml/validate.cc`):
the attention scores, patches² x 16 heads, have a sample stride past
int32 elements from about 11,585 patches (2,896 cells), although their
fourth dimension is 1. The contract's limit is therefore bounded at the
largest measured fit, **2,304 cells** (`image.input` `max_pixels`
2,304 x 32²; mtmd allows 4,096), so a larger image is fitted down rather
than refused at encode. Images past 2,304 cells take fewer rows than
mtmd gives them. Relaxing the stride check where a dimension is 1, or a
flash-attention path for the tower, would lift it (left for later). The
bound changed the stored spec: the tower was re-imported
(`b397dd9e…`; first `2b10e0e0…`, whose spec differed only in `max_pixels`) and the approval re-pinned (spec `33f9a4e4…`).

## The chat route (qualified under the amended statistic)

`vision_qwen_gpu_test` `QwenVisionLlmGpu.ChatImagePromptScoresMatchMtmd`:
Qwen3.8-27B Q4_K_M (`d8810caf…`) with `encoder = qwen38-vision`, served as
one `VisionLlm`; the two-image request (OpenAI parts: `shapes.png`,
`photo.jpg`) through `PrepareChat`, `FitChatImages` and `Encode`; the
prompt through the second image and 8 text rows, the other 47 rows
teacher-forced through decode steps, scored against P3b-1a's mtmd golden.

- **What holds.** The rendering after the chat template's preamble (its
  42-token default system turn, which mtmd's raw prompt lacks) is mtmd's
  tokenization token for token. Serving fits `shapes.png` (448 x 336) to
  448 x 352 (aligned, centred on black) and `photo.jpg` to 640 x 480; the
  spans' rows and grids are mtmd's (154, 14 x 11; 300, 20 x 15), and not
  bidirectional (`non_causal: false`). Serving's rows (its libjpeg-turbo
  decode and fit, then the tower) differ from mtmd's by relative RMS
  0.0159 and 0.0184 (least row cosine 0.99870, 0.99273), inside twice
  mtmd's own encoder spread on these images (flash off: 0.0121, 0.0178;
  the CPU: 0.0128, 0.0179).
- **The first registered gate failed on one statistic.** Under P3b-1a's
  bounds (`../m35-p3b1-mrope/bounds.json`; job `p3b1b-gpu4`): mean |Δnll|
  0.1152 (≤ 0.2031), p99 |Δnll| 1.220 (≤ 1.976), top-32 mean 1.110
  (≤ 1.523), hard mismatches 2 (≤ 8) pass; **the p99 of the per-row
  top-32 difference is 13.59 against 7.693**. Those bounds held mtmd's
  encoder rows fixed, so [prereg-chat-v2.json](prereg-chat-v2.json)
  (SHA-256 `0fd2bbdd5a756abb0abea950363d0d77e3608bc678d6bb57a6b9c263911e96b0`
  as registered; `a1bfadbe2e505b213797967cc385ef7d8e4fd5a7707384f08c7957f09b32d843`
  with the amendment's notes below, **disclosed not blind**) re-gated on mtmd's spread with its own encoder
  geometries varied too (job `p3b1b-ref3b` on `spark-b`,
  [variance/qwen38-logits-encoder.json](variance/qwen38-logits-encoder.json):
  the tower's flash attention off, on the CPU, and with text flash
  attention off; worst top-32 p99 3.64, mean 0.788). The resulting
  [bounds-chat-v2.json](bounds-chat-v2.json) (SHA-256
  `dde8543ba86efcbe3e6244d2378d98a5f1436fd8df9ba3042aeadcdce4257077`) keep
  the p99 top-32 bound at 7.693, so the arm **fails v2 the same way** (job
  `p3b1b-chat1`).
- **Where it fails.** One row: position 476, whose target the model is
  certain of (log-probability -0.0000 on both sides); the difference is a
  tail token of mtmd's top 32 (rank 8, token 9766) at -31.87 in mtmd and
  -45.46 natively, a probability of about 1e-14 against 1e-20. Every other
  row is within 7.693.
- **The path is not the cause.** The same vision LLM with mtmd's own
  encoder rows injected in place of the tower's passes every bound (mean
  |Δnll| 0.0929, p99 1.093, top-32 mean 0.804, p99 4.253, 47 of 47 agree),
  as P3b-1a's injected arm did. The difference is the tower's rows, whose
  shift from mtmd's is within mtmd's own encoder spread yet moves that
  tail token further than mtmd's own encoder variants do (their largest
  top-32 difference on any row 4.72).
- The placeholder-token control: mean |Δnll| 1.021, above the mean bound.

Under the statistic as first registered, the chat route was not qualified.

### Protocol amendment: the top-32 floor (orchestrator, 2026-11-13)

The orchestrator amended the top-32 statistic for every top-32 gate
([workflow.md](../../workflow-reference.md#ground-rules)): both sides'
log-probabilities are clamped at −20 nats before differencing, since a
token at −31.9 against −45.5 nats measures tail agreement, not quality.
**It was made after seeing this result, so it is not blind here.**

Recomputed on the existing data, without a new run:

- Unchanged by the floor (it applies to the top-32 statistic alone):
  mean |Δnll| 0.1152, p99 |Δnll| 1.220, hard mismatches 2.
- The top-32 mean can only fall (the clamp moves no pair apart): at most
  1.110, within 1.576 (v2) and 1.523 (v1).
- The top-32 p99 over 47 rows is the largest row. Every row but 476 was at
  most 7.693 before the floor (the run printed each row above it, and only
  476 was), so it is at most that after. Row 476's printed worst token
  (−31.87 against −45.46) falls to 0. **Its other 31 tokens' differences
  were not recorded**, so its floored worst, and with it the p99, is not
  determined by the existing data.
- The bounds: mtmd's spread under the floor can only be smaller than the
  spread the bounds were written from, so floored bounds would be at most
  the current ones (p99 7.693). The reference runs' per-row scores
  (`rows.jsonl`) were deleted at the slice's cleanup, so the floored bounds
  are not recomputed.

### The amended gate (jobs `p3b1b-ref4` and `p3b1b-chat2`)

The floor went into the shared comparison (`gemma3_mtmd_golden.compare`,
`TOPK_FLOOR`) and the native test's `Score`, and both reference reports
were rebuilt in one job on `spark` (`p3b1b-ref4`): the golden geometry
(`on512`), its repeat, P3b-1a's five text geometries and this slice's
three encoder geometries, nine loads, one floored report
([variance/qwen38-logits-floor.json](variance/qwen38-logits-floor.json):
the repeat bit-equal, every |Δnll| statistic as P3b-1a's report had it, so
the rerun reproduces the golden's run). Every run's per-row scores are kept
on `spark` (`~/.local/share/llmp/references/m35-p3b1b/floor-runs/`) until
landing. [bounds-chat-floor.json](bounds-chat-floor.json) (SHA-256
`be8b4554b676068148c55cc5994e47e4c0537956416629c30266a96f73a484c6`;
twice mtmd's floored worst) governs:

| Arm (47 rows; job `p3b1b-chat2`, spark-b) | mean / p99 \|Δnll\| | top-32 mean / p99 (floored) | hard | verdict |
| --- | --- | --- | --- | --- |
| bounds | 0.2260 / 1.976 | 1.387 / 5.856 | 8 | |
| the tower's rows at their grids (serving's path) | 0.1152 / 1.220 | 0.736 / 3.577 | 2 | **pass** |
| diagnostic: mtmd's rows through the same path | 0.0929 / 1.093 | 0.635 / 2.312 | 0 | within |
| reported: the photo from `photo-a.png` | 0.1152 / 1.220 | 0.736 / 3.577 | 2 | within |
| control: the placeholder's token rows | 1.0214 / 6.329 | 5.725 / 15.78 | 15 | above the mean bound, as required |

The gating arm prints every row (target and floored worst token), so its
statistics can be recomputed from the job log. The `photo-a.png` arm is
bit-equal to the `photo.jpg` arm: serving's libjpeg-turbo decode of the
photo gives the same pixels as Pillow's (P3a-3c's finding), so the
difference to mtmd's rows on that image is mtmd's stb_image decode and the
tower, not serving's decode or fit. The arm also passes P3b-1a's bounds and
v2's under the floored statistic.

Image serving on Qwen3.8-27B (`encoder = qwen38-vision`, approval
`qwen3.8-27b-vision-bf16`) therefore counts as qualified, under a
statistic amended after its first result was seen (disclosed above).
