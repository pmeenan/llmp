<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# VEncFA: encoder tower flash attention, measured, not adopted

Slice VEncFA (M3.5) ran the encoder towers' bidirectional attention
(`attention.spatial`) on GGML's group-one MMA flash attention without a mask,
in place of `mul_mat` scores. The kernel takes F16 K and V, so the change is a
D-126 numerical change: `attention.f16_operands` (`kF16AttentionOperands`),
applied by the planner pattern `f16_attention_operands` only where accepted
evidence grants it.

**Decision (orchestrator, 2026-11-13; rule 11, a speed-for-quality trade is an
opt-in per-alias mode, off by default).** The F16 operand grant is faster but
fails two quality gates against independent truth on the GB10, so no evidence
record is accepted: the default path stays exact, `kQMostCells` stays 2,304 and
the three `qwen3vl_merger` approvals keep their pins (`b397dd9e…`, `810bbcce…`,
`c85750c2…`). The plumbing stays, inert without a record (below).
[VEncFA-2 in plan.md](../../plan.md) owns the next attempt: a flash path that
keeps Q and P in F32.

## Quality: two gates failed on the GB10

| Gate (GB10, spark-native) | With F16 operands | Main (exact) | Bound |
| --- | --- | --- | --- |
| Gemma 4 31B tower, `shapes.png`, min row cosine | 0.9753 | 0.9916 | 0.9851 |
| `ClefImagesBf16AgainstUpstreamFp32Tower` case 0 | 0.00121 | 0.00076 | 0.001 |

The Qwen tower against transformers float32 passed on the GB10 (merged
rel_rms, min row cosine: wide 0.02291, 0.98957; tall 0.01347, 0.99963;
square 0.00740, 0.99972) and on the RTX 3080 Ti (wide 0.0295, 0.9679 against
the exact path's 0.0157, 0.9937; tall 0.0169, 0.9969 against 0.0114, 0.9995;
square 0.0078, 0.9993 against 0.0080, 0.9997; bounds 0.0599/0.9538,
0.0703/0.9909, 0.0561/0.9954). Gemma 3 and Gemma 4 26B passed. The bounds are
the existing gates' own, never widened.

**Cause.** GGML's MMA flash kernel rounds not only K and V but also Q and the
softmax probabilities P to F16 before its tensor-core products. The grant's
evidence covered the K/V rounding; Q and P add error the gates see on the
sharper towers (Gemma 4 31B, Clef's BF16 case).

## Speed: the Qwen tower, per image (warm second run, seconds)

`QwenTowerGpu.TheLargestImagesEncode`; square images of the given side, so
cells are (side / 32)^2.

| Side (px) | Cells | GB10 F16 | GB10 exact (a159ab51 refbuild) | RTX 3080 Ti F16 | RTX 3080 Ti exact |
| --- | --- | --- | --- | --- | --- |
| 1024 | 1,024 | 0.473 | 1.094 | 0.309 | 0.472 |
| 1152 | 1,296 | 0.665 | 1.724 | 0.410 | |
| 1280 | 1,600 | 0.890 | 2.545 | 0.507 | |
| 1408 | 1,936 | 1.173 | 3.538 | 0.657 | |
| 1536 | 2,304 | 1.471 | 4.786 | 0.840 | over the 8 GiB cap |
| 1792 | 3,136 | 2.342 | outside the fit | 1.264 | refused |
| 2048 | 4,096 | 3.855 | outside the fit | 1.849 | refused |

The F16 path is 2.3 to 3.3 times faster on the GB10 and is the only one that
encodes past about 2,896 cells (the exact path's `mul_mat` int32 stride on the
score matrix). Clef-Flash's image encodes were 0.037 to 0.17 s against 0.053
to 0.28 s. The exact path therefore keeps the 2,304-cell cap.

## What stays (inert without a record)

With no accepted evidence record the pattern never fires and the exact path is
unchanged: tower rows are bit-equal to main's on the Qwen and Gemma towers.

- `NumericalPipeline::kEncoder` (a typed encoder stage's own record kind) and
  the typed-pipeline grant wiring in `component_build_pipeline.cc`. This is a
  bug fix: typed pipelines previously received no numerical grants at all.
  Typed numerics also flow through `engine_pipeline`.
- The `f16_attention_operands` pattern, the head-72 kernel instances, the
  maskless capability of `ggml.flash_attn_ext.mma_common` and
  `MasklessTowerAttentionMatchesTheReference` (now including cases of 1,024 or
  more rows over cells that are a multiple of 256).
- The media counters (`VisionLlm::media_times`: decode, resize and tower
  nanoseconds, also in the vision report) and `LLMP_TEST_TOWER_CAP_GIB` for a
  tower fixture on a discrete device's smaller memory.

No opt-in mode is added in this slice.

## Registered before the runs

[prereg.json](prereg.json) holds the truth, the bounds, the speed rule and
the decision tree. Its decision tree's second and fourth rows applied: a Gemma
tower outside its bounds, and a Qwen/Clef stage outside the rule, drop the
records.

- **Truth:** P1c's transformers float32 tower (TF32 off), with the goldens
  held under `references/m35-p1c`.
- **Bound:** at each stage, twice transformers' own BF16-against-float32
  spread (P1c's rule, factor 2).
