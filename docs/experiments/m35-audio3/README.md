<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# AUDIO-3: Gemma 4 E4B image + audio in one turn (reference side)

The deciding gate's reference: transformers' `Gemma4ForConditionalGeneration` on the release's
weights, one user turn holding one image and one audio clip, the F32 arm's greedy answer
teacher-forced in every arm. Bounds are written from the arms alone
([`bounds_audio3.py`](bounds_audio3.py), rule text in [`bounds-audio3.json`](bounds-audio3.json)),
before any native run.

## Inputs and pins

| Item | Identity |
| --- | --- |
| Model | `google/gemma-4-E4B-it@ee0ef6023621cff504d758262d4e04895a5af4a2` (one `model.safetensors`), from the archive |
| Reference | transformers 5.22.1, `llmp-hf-reference:20261103@sha256:0b06d0aa…`, eager attention, TF32 off, offline |
| Images | [`../m35-p3a-vision/inputs/`](../m35-p3a-vision/inputs/): photo, shapes, small, tall, wide, fitted as llama.cpp mtmd fits them (`vision_hf_gemma4_golden.py` `target_size`/`fit`: 70 to 1120 soft tokens, bicubic, aspect kept on black), 16 x 16 patches and (x, y) positions fed as `pixel_values` / `image_position_ids`; not the processor's 280-token resize |
| Clips | [`../m35-p4-audio/inputs/`](../m35-p4-audio/inputs/): lights, library, garden, forecast, and `spread/sp01`..`sp06` (16 kHz 16-bit WAV, as `hf-transcribe` feeds them) |
| Instruction | "Transcribe the audio, then describe the image in one sentence." after both media parts |
| Answer | F32 eager greedy, at most 96 new tokens, stops at end of turn (`wide+garden` hits the 96 and is cut mid-sentence; it is scored as is) |
| Generator | [`tools/reference/mixed_gemma4_golden.sh`](../../../tools/reference/mixed_gemma4_golden.sh), [`.py`](../../../tools/reference/mixed_gemma4_golden.py) |

Ten samples; the clip comes first in four (`shapes+library`, `tall+sp02`, `photo+sp03`,
`small+sp04`). Each sample's part order, names, fitted size, image soft-token count and the
positions of both media runs are in the golden's `settings.json`.

## Arms and measured spreads

Arms: `f32` (truth, generates the answers), `f32b` (F32 again), `bf16` (whole model BF16).
F32 against F32: distance 0.00000 on every sample (this stack is deterministic).
Spread = mean |dlog-prob| over the answer positions, BF16 against F32; agree = BF16 argmax equals
F32's argmax / equals the scored target.

| Sample | Order | Image rows | Positions | Spread | Largest other | Agree (F32 / target) | Bound min_agree (F32 / target) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `photo+lights` | image-first | 130 | 40 | 0.02011 | 0.03714 | 39 / 38 | 38 / 36 |
| `shapes+library` | audio-first | 80 | 50 | 0.01089 | 0.03714 | 49 / 48 | 47 / 45 |
| `small+sp01` | image-first | 77 | 35 | 0.01773 | 0.03714 | 35 / 34 | 33 / 31 |
| `tall+sp02` | audio-first | 90 | 37 | 0.00790 | 0.03714 | 37 / 36 | 35 / 33 |
| `wide+garden` | image-first | 190 | 98 | 0.00274 | 0.03714 | 98 / 96 | 93 / 89 |
| `photo+sp03` | audio-first | 130 | 22 | 0.03714 | 0.03292 | 21 / 20 | 21 / 20 |
| `shapes+forecast` | image-first | 80 | 78 | 0.00815 | 0.03714 | 78 / 77 | 74 / 70 |
| `small+sp04` | audio-first | 77 | 49 | 0.02834 | 0.03714 | 48 / 47 | 46 / 44 |
| `tall+sp05` | image-first | 90 | 14 | 0.03292 | 0.03714 | 14 / 13 | 13 / 12 |
| `wide+sp06` | image-first | 190 | 45 | 0.01353 | 0.03714 | 45 / 44 | 42 / 40 |

Pool: mean 0.01794, sd 0.01156, largest 0.03714 (`photo+sp03`), lowest BF16 agreement fraction
0.9545 (vs F32's argmax) and 0.9091 (vs the target). Every sample's score bound is therefore
0.03714 (`mean_abs_nll`).

## Vision tower (R1)

E4B's vision tower (clipped linears, standardize false) has its own golden and bounds:
[`../m35-audio3-e4b-hf/golden/`](../m35-audio3-e4b-hf/golden/) and
[`../m35-p3a-vision/bounds-gemma4-e4b-v2.json`](../m35-p3a-vision/bounds-gemma4-e4b-v2.json)
(`vision_mtmd_golden.sh hf-encode/pack-hf OUT gemma4-e4b hf`, the seven images of
`bounds_gemma4_v2.py`).

## Commands, hosts, jobs (2026-11-21)

    # vision: spark-b, job audio3-ref-r1 (--gpu-functional --mem 12G)
    tools/reference/vision_mtmd_golden.sh hf-encode OUT gemma4-e4b hf checkpoint cuda float32
    tools/reference/vision_mtmd_golden.sh hf-encode OUT gemma4-e4b hf-bf16 checkpoint cuda bfloat16
    tools/reference/vision_mtmd_golden.sh pack-hf OUT gemma4-e4b hf
    python3 docs/experiments/m35-p3a-vision/bounds_gemma4_v2.py --tower gemma4-e4b --f32 OUT/runs/gemma4-e4b/hf \
        --bf16 OUT/runs/gemma4-e4b/hf-bf16 --experiment m35-audio3-e4b-hf \
        --file gemma4-e4b_hf_encoder.safetensors --out docs/experiments/m35-p3a-vision/bounds-gemma4-e4b-v2.json
    # mixed: spark, job audio3-ref-r2 (--gpu-functional --mem 64G, 10 min of steps)
    tools/reference/mixed_gemma4_golden.sh hf-mixed OUT f32 float32
    tools/reference/mixed_gemma4_golden.sh hf-mixed OUT f32b float32 f32
    tools/reference/mixed_gemma4_golden.sh hf-mixed OUT bf16 bfloat16 f32
    tools/reference/mixed_gemma4_golden.sh pack OUT f32=f32 f32b=f32b bf16=bf16
    python3 docs/experiments/m35-audio3/bounds_audio3.py --runs OUT/runs --out docs/experiments/m35-audio3/bounds-audio3.json

Goldens stay on both Sparks: `~/.local/share/llmp/references/m35-p3a3/m35-audio3-e4b-hf/golden/`
(`gemma4-e4b_hf_encoder.safetensors`) and
`~/.local/share/llmp/references/m35-audio3/mixed/golden/` (`audio3_mixed.safetensors`: tensors
`<f32|f32b|bf16>.ids.<i>`, `.score.<i>`, `.top.<i>` as F32 and `pixels.<i>` U8 [H, W, 3]); their
provenance is [`golden/mixed/provenance.json`](golden/mixed/provenance.json).

## Native results (2026-11-21)

`MediaMixedGpu` (`tests/unit/media_mixed_gpu_test.cc`), `spark-native` on `spark-b`, job
`audio3-gate6` (`--gpu-functional --mem 40G`; measured peak 29 GiB), on main `6782b0aa` plus this
slice (uncommitted). Imports in the suite: vision `dce0f365…` (211 tensors), audio `4a72eb9a…`,
decoder BF16 `ce3c9ee5…`, all from `unsloth/gemma-4-E4B-it-GGUF@bfc15c38`. Bounds files' SHA-256
as the test printed them: `bounds-gemma4-e4b-v2.json` `4b52c7a4…`, `bounds-audio3.json`
`97e03f77…`. Every gate passes.

Vision tower alone, against transformers F32 (bounds: its own BF16 spread on each image):

| Image | Rows | rel RMS (bound) | min row cosine (bound) |
| --- | --- | --- | --- |
| photo | 130 | 0.004325 (0.016762) | 0.999932 (0.999323) |
| tall | 90 | 0.004546 (0.020114) | 0.999939 (0.998685) |
| wide | 190 | 0.004878 (0.019223) | 0.999897 (0.998547) |
| shapes | 80 | 0.003051 (0.012444) | 0.999949 (0.999253) |
| small | 77 | 0.004584 (0.022912) | 0.999950 (0.996724) |
| screen1 | 920 | 0.003685 (0.013200) | 0.999914 (0.999015) |
| large | 1064 | 0.007276 (0.042203) | 0.999309 (0.981654) |

One turn with an image and a clip, the F32 answer teacher-forced through the chat route's own
path on the BF16 decoder (bound: mean |dnll| 0.03714 on every sample; agreement with the target):

| Sample | Order | Scored | mean \|dnll\| | Agree (bound) | Tokens differing from transformers' |
| --- | --- | --- | --- | --- | --- |
| `photo+lights` | image-first | 40 | 0.00313 | 38 (36) | 0 |
| `shapes+library` | audio-first | 50 | 0.00183 | 49 (45) | 0 |
| `small+sp01` | image-first | 35 | 0.00378 | 34 (31) | 0 |
| `tall+sp02` | audio-first | 37 | 0.00338 | 36 (33) | 0 |
| `wide+garden` | image-first | 98 | 0.00026 | 96 (89) | 0 |
| `photo+sp03` | audio-first | 22 | 0.00875 | 21 (20) | 0 |
| `shapes+forecast` | image-first | 78 | 0.00172 | 77 (70) | 0 |
| `small+sp04` | audio-first | 49 | 0.00290 | 48 (44) | 0 |
| `tall+sp05` | image-first | 14 | 0.00234 | 13 (12) | 0 |
| `wide+sp06` | image-first | 45 | 0.00293 | 44 (40) | 0 |

Exact invariants (`MixedPartsAreKeyedAndEncodedIndependentlyOfTheirPeer`): the image's rows are
byte-identical beside another clip and the clip's beside another image (in the other order), the
two kinds' media keys are distinct and in prompt order, the report carries both `images` and
`audio`, and a repeated prompt's logits are byte-identical. A model with only one of the towers
refuses the other kind with `400`, and two encoders of one kind are refused at setup
(`AModelRefusesTheKindItHasNoEncoderFor`).

Before these runs, every encode failed with "image stage: no lease: image stage failed": the
suite encoded on a model no swap had activated, whose weight files were closed (RE-092; the
harness now activates it, and the refusal names the closed files). The first full run also found
the spread clips under a wrong path. Neither touched a bound.

## Provenance stamp

Generated 2026-11-21 on `spark` (mixed) and `spark-b` (vision) by the files above at this tree's
state (uncommitted when written). The bounds were written before any native run; the native
results above were measured on `spark-b` the same day.
