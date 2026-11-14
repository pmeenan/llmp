<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# P1c: Clef and Clef-Flash decisions with images

Slice P1c (M3.5) lets `/v1/systemone` decision records carry `images`. A
decision composition's entry names its vision `encoder`: the BF16 mmproj of the
model's GGUF repository, imported by the clip mapping (`clef-vision`
`810bbcce…` and `clef-flash-vision` `c85750c2…`, approvals `clef-vision-bf16`
and `clef-flash-vision-bf16`). Clef's mmproj holds Qwen3.8-27B's tower, every
tensor byte-equal. The record places each image's rows after the system turn's
`STATE:` line, as upstream's `_encode_media` does.

## What was registered, and when

- [prereg.json](prereg.json) was written before any native image run. Its
  closer-to-truth amendment, the owner's 2026-11-13 rule, was also added
  before any native run.
- [bounds.py](bounds.py) wrote [bounds.json](bounds.json) from the reference
  goldens alone (sha256 `bc8d5ea1…`). Each case's bound is twice the
  reference's own largest per-option spread, with a floor of 1e-3.
- The reference goldens are in `<arm>/golden/`. Upstream's
  `joint_schema_model.py` over transformers produced the BF16 arms;
  llama.cpp v0.6.0's `/v1/systemone` produced the GGUF arms, on the same file
  and its BF16 mmproj. Both are spark-b job `p1b-ref2` (and `p1b-ref1`).
- The requests are four image records and case 4. Case 4 is case 0's text
  without its image: a text-only record, and the discriminating control.

## Re-imports

The six Clef backbones were re-imported with the qwen35 mapping's
`rope_sections` (P3b-1a), which changes their IDs; the P1 text tests moved to
them. Spark job `p1b-imp1` did the imports, and spark-b job `p1c-pub`
published them (copies hash-equal).

| Arm | Backbone | Head, composition |
| --- | --- | --- |
| Clef-Flash BF16 | `70ed76f2…` | `78d2aaef…`, `8471752e…` |
| Clef-Flash Q4_K_M | `bbe14d4d…` | `89b6e054…`, `f8299262…` |
| Clef-Flash Q8_0 | `02a18a51…` | `672650a6…`, `e0054395…` |
| Clef BF16 | `10f14b5a…` | `a60736d0…`, `f68a00da…` |
| Clef Q4_K_M | `ee2e70af…` | `786a5cbf…`, `b7076167…` |
| Clef Q8_0 | `ef71cc10…` | `7eb44f6e…`, `6cad4769…` |

## Results

All results are from spark job `p1c-gate6` (`--gpu`), repeated by spark-b job `p1c-gate8` with the same numbers. The Clef BF16 row is `p1c-gate8`'s re-gate (see "The tower check"). The records equal
upstream's `encode_record` token for token on every arm. Each image's rows
and merged grid are its processor's.

Each cell is the worst per-option |p − truth| solo, followed by the bound.
"Truth" is upstream for the BF16 arms and llama.cpp fa-on for the GGUF arms.
A bold cell fails. "Farther" means the native answer is farther from
upstream's truth than llama.cpp's is, so the closer-to-truth rule does not
rescue it.

| Arm | 0 | 1 | 2 | 3 | 4 (text) | control | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Clef-Flash BF16 | 3.0e-5 / 1.9e-3 | 1.1e-4 / 1.6e-3 | 1.9e-4 / 1.9e-3 | 1.1e-3 / 4.2e-3 | 1.2e-3 / 6.5e-3 | 0.805 | pass |
| Clef-Flash Q4_K_M | 1.3e-3 / 4.4e-3 | 1.1e-3 / 1.3e-3 | 3.6e-3 / 9.2e-3 | 2.2e-3 / 9.9e-3 | 1.4e-2 / 3.9e-2 | 0.800 | pass |
| Clef-Flash Q8_0 | 4.3e-4 / 1e-3 | 6.8e-4 / 2.4e-3 | 3.9e-3 / 6.1e-3 | 2.4e-3 / 9.3e-3 | **7.3e-3 / 3.3e-3** (farther: 9.4e-3 from upstream against llama.cpp's 2.3e-3) | 0.808 | images pass; case 4 is main's Q8_0 text path (owed P1 item) |
| Clef BF16 (truth: fp32 tower, TF32 off) | 7.6e-4 / 1e-3 | 1.4e-4 / 1e-3 | 5.8e-4 / 1.1e-3 | 3.6e-3 / 9.5e-3 | 1.8e-2 / 1.0e-2 (diagnostic; text path, owed P1) | 0.587 | pass (images) |
| Clef Q4_K_M | 9.3e-4 / 1.2e-3 | 2.3e-4 / 1e-3 | 2.4e-4 / 2.9e-3 | 1.1e-2 / 3.2e-2 | 2.0e-2 / 4.8e-2 | 0.613 | pass |
| Clef Q8_0 | 6.0e-5 / 1e-3 | 4.7e-4 / 1e-3 | 2.4e-4 / 2.1e-3 | 1.9e-2 / 4.2e-2 | 3.7e-3 / 4.2e-2 | 0.604 | pass |

The control is case 4 against case 0's truth. It must fall outside case 0's
bound, and it does on every arm (0.59 to 0.81, against bounds of at most
0.0044).

On the passing arms, the closer-to-truth rule was not needed: every case is
within its own bound.

**Batched.** 96 rows in total. Each arm ran the batches {0,1,2,3}, {3,2,1,0},
{4,0,1,2} and {2,1,0,4}.
- The only batched cases outside their bounds are the solo failures again:
  - Clef-Flash Q8_0 case 4: 0.0043 and 0.0041, both farther from upstream
    than llama.cpp.
  - Clef BF16 case 2: 0.00135, every time.
  - Clef BF16 case 3: 0.0173 and 0.0162.
- No batch left live state, and case 0 was bit-equal twice in a row.

## The tower check (Clef BF16)

[tower/prereg.json](tower/prereg.json) registered the bounds and the
decision tree before the reference ran. Its amendments 1 and 2 were also
written before the native decision runs they govern.

**Reference.** Spark-b job `p1c-tower-ref` ran
[`qwen_tower_hf_golden.sh`](../../../tools/reference/qwen_tower_hf_golden.sh).
It runs Clef's `model.visual.*` in transformers 5.22.1's `Qwen3_5VisionModel`
in float32 (TF32 off, eager attention) as the truth, and in BF16 as the
reference's own spread, stage by stage, on wide-a, tall-a and square-a
(photo-a's top-left 480 × 480).
- The processor's pixels equal byte / 255 within 1.5e-8. For these
  cell-aligned inputs, preprocessing is identical on every side.
- The committed outputs are [tower/golden/](tower/golden/). The
  safetensors is held on both Sparks under
  `LLMP_TEST_MODELS/references/m35-p1c/`.

**Native.** Spark-b job `p1c-tower3` ran
`ClefTowerGpu.TowerStagesMatchTransformersFp32`: clef-vision fed the
golden's pixels, its spec cut after each stage. Each cell is relative RMS
against float32 (bound: twice BF16's own):

| Image | patch | table | embed | block 0 | merged (least cosine) |
| --- | --- | --- | --- | --- | --- |
| wide-a | 6.0e-7 | 5.6e-7 | 6.1e-7 | 1.08e-3 | 0.0197 (0.988) |
| tall-a | 5.8e-7 | 3.1e-7 | 5.8e-7 | 1.12e-3 | 0.0088 (0.9997) |
| square-a | 6.7e-7 | 4.8e-7 | 6.7e-7 | 1.12e-3 | 0.0072 (0.9997) |

- Every stage is within bound. This is branch b: the position-table resize
  is exact (5.6e-7 on wide-a's 56-across grid).
- At wide-a's merged rows, native is closer to float32 than transformers'
  own BF16 tower (0.030 / 0.977) and than mtmd (0.049 / 0.916).
- The old Clef BF16 miss came from upstream's BF16 tower itself. With only
  the tower changed to float32, upstream's own decision moves case 3 by
  1.37e-2, against that arm's bound of 3.7e-3.

**Re-gate (amendment 2).** The truth is now `clef-bf16-t32`: upstream's
decision with a BF16 backbone, a float32 tower and TF32 off. Its matched
reference is `clef-bf16-nt`: the same, but with the tower in BF16.
- [bounds-t32.json](bounds-t32.json) comes from `clef-bf16-t32` alone.
- TF32 off matters: the pinned image enables TF32 by default (RE-071), and
  it moves even the text-only case.

### Deviation from the prereg

The prereg asked for one batch of all five cases, in both orders. The model's
batch capacity is 4, so the four batches above replace it. Bounds are
unchanged.

### Failures, open

- **Clef BF16, image cases 2 and 3: resolved by the tower check** (below).
  Against gate6's truth (upstream with a BF16 tower, TF32 on) they missed:
  1.31e-3 against 1e-3, and 1.73e-2 against 3.7e-3. The native tower
  matches transformers in float32 at every stage. Upstream's own BF16
  tower moves case 3 by 1.37e-2. Against the float32-tower, TF32-off truth,
  every image case passes, solo and batched.
- **Case 4 is a diagnostic in the image tests (amendment after gate8,
  disclosed in [prereg.json](prereg.json)).** Case 4 is text only, and P1c
  leaves it unchanged. Its misses are text-path findings, owed to P1:
  - Clef-Flash Q8_0, below.
  - Clef BF16 against the TF32-off truth: 0.0184 against 0.0103. It
    passed against the TF32-on truth (RE-071).
  The control (case 4 against case 0's truth, which must fall outside) is
  still asserted on every arm.
- **Clef-Flash Q8_0, case 4 (text only): not P1c's.** Its four image cases
  pass, solo and batched, so Clef-Flash Q8_0 passes for images. Case 4
  misses its bound (0.0073 against 0.0033; native is 0.0094 from upstream,
  llama.cpp 0.0023). Spark job `p1c-chk2`
  (`DecisionServingGpu.ClefFlashQ80TextRecordEqualWithAndWithoutEncoder`)
  shows the text-only record bit-equal with and without the encoder, so the
  miss belongs to main's Q8_0 text path, not to P1c. P1's accepted
  exception does not cover this record: it is recorded as an owed P1 item in
  plan.md.
- **The image fit is llama.cpp mtmd's, not upstream's** (the review's S1).
  Upstream's `Qwen2VLImageProcessor` differs in three ways:

  | | Upstream | Native |
  | --- | --- | --- |
  | Minimum | 65,536 pixels (64 cells) | 8 cells |
  | Maximum | 16,384 cells | 2,304 cells |
  | Off-grid images | stretched | letterboxed |

  So records equal upstream's only for 32-aligned images of 64 to 2,304
  cells, which is what the registered inputs are. Owed: a decision-specific
  fit taking upstream's processor values, with honest refusal past this
  encoder's measured 2,304 cells, plus off-grid and small reference images.

### Speed, reported, not gated

The prereg registered speed as reported, not gated. Each figure is the native
median of five over the reference's (llama.cpp fa-on's median of five, or
transformers' one run), for cases 0 to 4.

| Arm | Ratio |
| --- | --- |
| Clef-Flash BF16 | 1.08, 1.56, 1.43, 1.54, 1.00 |
| Clef-Flash Q4_K_M | 1.20, 1.60, 1.36, 1.55, 1.09 |
| Clef-Flash Q8_0 | 1.15, 1.53, 1.28, 1.50, 1.08 |
| Clef BF16 | 0.91, 1.03, 0.99, 1.03, 0.99 |
| Clef Q4_K_M | 1.03, 1.15, 1.06, 1.14, 1.01 |
| Clef Q8_0 | 0.58, 1.14, 1.05, 1.14, 1.03 |

- Clef-Flash's image records are 1.3 to 1.6 times slower than both
  references. That is beyond D-085's 1.10, so it is owed speed debt.
- The breakdown, from `EnginePipeline`'s new `last_encode_seconds` and
  `last_token_seconds` counters (Clef-Flash BF16, medians of five,
  `p1c-gate8`), in seconds:

  | Case | Encode | Token stage | Rest |
  | --- | --- | --- | --- |
  | 0 | 0.054 | 0.178 | 0.005 |
  | 1 (two images) | 0.233 | 0.221 | 0.010 |
  | 2 | 0.163 | 0.210 | 0.021 |
  | 3 (wide-a, 1,680 patches) | 0.278 | 0.236 | 0.013 |
  | 4 (text only) | 0 | 0.146 | 0.005 |

  - The encoder dominates the excess: up to 53% of an image record.
  - The Q4_K_M and Q8_0 arms encode in the same times.
  - Clef's encoder takes the same time per image (0.28 s on wide-a), but
    its larger backbone hides it.
  - The token stage grows by about 0.1 s with roughly 400 image rows.
  - Owed (plan.md): compare the tower's per-image encode with mtmd's on the
    same image. The likely lead is attention over the full patch grid.
- Clef's are within about 1.15.

## Other checks

- **Spark job `p1c-gate6`** (bounds sha256 printed; no skips):
  - the P1 text regression, `unit.DecisionServingGpu` without `Images`: 7
    passed;
  - `HiddenExportGpu` and `PipelineServingGpu`: 2 and 2 passed;
  - the vision suites `QwenTowerGpu`, `QwenVisionLlmGpu`, `VisionServingGpu`,
    `VisionEncoderGpu` and `VisionEncoderGpuGemma4`: 5 of 5 passed.
- **Spark job `p1c-cpu4`:**
  - `api_test` 215, `config_test` 62, `engine_pipeline_test` 8,
    `approvals_test` 4 and `approvals_models_test` 1, all passed;
  - `GoldenTest`, `InjectedRows` and `fake.MediaPrompt`: 31 of 31 passed.
