<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 P3b-1a: multi-section rotary positions (M-RoPE) on Qwen3.8-27B

Slice P3b-1's first part: an image's rows placed by their merged grid
(M-RoPE) through the engine and the runtime, on a served Qwen3.5-family
model, before its tower (P3b-1b) exists. The model takes llama.cpp mtmd's
own encoder rows for the images of mtmd's chat prompt as injected rows
([engine.md, "Injected rows" and "Rotary positions"](../../engine.md#injected-rows)),
each image at its grid through `Llm::Branch::BeginMediaPrompt`, and the
rows after the images are teacher-forced through decode steps (which carry
the images' rotary shift). This report records the inputs, the reference,
its own spread, the bounds written from it before the first native run,
and the native runs.

> **Top-32 floor (2026-11-13).** The shared comparison
> (`tools/reference/gemma3_mtmd_golden.py` `compare`) floors both sides'
> log-probabilities at −20 nats in its top-32 statistic from 2026-11-13
> (the orchestrator's protocol amendment, [workflow.md](../../workflow-reference.md#ground-rules)).
> The top-32 numbers committed here were measured before it, unfloored.

## Inputs and pins

| Item | Identity |
| --- | --- |
| Checkpoint | `ggml-org/Qwen3.8-27B-GGUF@71bc7b627595dc8a91039addd9c791ae548d6747`: `Qwen3.8-27B-Q4_K_M.gguf` (the text model, `qwen35` architecture, `rope.dimension_sections` [11, 11, 10, 0]) and `mmproj-Qwen3.8-27B-BF16.gguf` (the tower, `qwen3vl_merger`, no DeepStack layers), from the archive |
| Artifact | `llmp import` of the Q4_K_M with this slice's qwen35 mapping (its attention instances carry `rope_sections` [11, 11, 10, 0]): `d8810caf0a9bdb2156cae2a94b20842545c1099098b8a1e978225ea400cba29c` (the published v1 `9bdf990c…` predates `rope_sections`) |
| Images | `shapes.png` (448 x 336) and `photo.jpg` (640 x 480) from [`../m35-p3a-vision/inputs/`](../m35-p3a-vision/inputs/) |
| Prompt | [`inputs/two-images-qwen.txt`](inputs/two-images-qwen.txt): Qwen's chat turns around two media markers and a teacher-forced answer; mtmd tokenizes it into 10 text rows, `shapes.png`'s 154 rows (grid 14 × 11, n_pos 14), 3 text rows, `photo.jpg`'s 300 rows (20 × 15, n_pos 20) and 55 text rows (522 rows; the last text chunk starts at M-RoPE position 47, not row 467) |
| Reference | `llmp-llamacpp-reference:20261103` (`sha256:026eefe0…`), llama.cpp v0.6.0 `d8123504`; [`llamacpp_mtmd_mrope.cc`](../../../tools/reference/llamacpp_mtmd_mrope.cc) (derived from P3a's `llamacpp_mtmd_vision.cc`, which stays as it produced P3a's goldens) through [`qwen_mrope_golden.sh`](../../../tools/reference/qwen_mrope_golden.sh) and P3a's packer (`vision_mtmd_golden.py`) |

What llama.cpp does that the engine must match (read in the pinned source):
the `qwen35` text model rotates its full-attention layers by
`ggml_rope_multi` with `GGML_ROPE_TYPE_IMROPE` and the GGUF's sections
(`src/models/qwen35.cpp`); mtmd places an image's rows by
`mtmd_image_tokens_get_decoder_pos` (`MTMD_POS_TYPE_MROPE`: row i at
t = n_past, x = n_past + i % nx, y = n_past + i / nx; written to sections 0,
2 and 1) and advances n_past by `max(nx, ny)` (`mtmd_image_tokens_get_n_pos`);
text rows take one position, the same in each section. The KV cache's mask
stays causal in the rows' order (`llama_kv_cell_ext`'s 2D comparison).
`llamacpp_mtmd_mrope` checks every image row's decoder position against that
raster rule and records each image's grid and first position in the chunk
layout; it scores each text row by its row in the prompt.

## The reference's own spread (before any native run)

Job `p3b1-ref2` on `spark` (with the golden run `on512` from `p3b1-ref1`):
six runs of the same prompt, images and encoder rows (bit-equal in every
run), compared with the golden run over its 65 scored rows
([variance/qwen38-logits.json](variance/qwen38-logits.json)).

| Run vs the golden (`on512`: text flash attention on, decodes of 512) | mean / p99 / max \|Δnll\| | top-32 mean / p99 | hard / near ties |
| --- | --- | --- | --- |
| `on512b` (a repeat) | 0 / 0 / 0 | 0 / 0 | 0 / 0 |
| `off512` (flash attention off) | 0.0955 / 0.667 / 0.695 | 0.643 / 2.205 | 3 / 0 |
| `on16` (text decodes of 16) | 0.0814 / 0.462 / 1.705 | 0.593 / 2.653 | 0 / 0 |
| `off16` | 0.1015 / 0.948 / 1.205 | 0.761 / 3.847 | 4 / 0 |
| `on7` (text decodes of 7) | 0.0931 / 0.988 / 1.074 | 0.656 / 3.561 | 2 / 0 |

Goldens: [`golden/qwen38_logits.safetensors`](golden/) (the prompt's IDs,
the images' chunks with their grids in its settings, the scored rows) and
[`../m35-p3b1-mrope-encoder/golden/qwen38_encoder.safetensors`](../m35-p3b1-mrope-encoder/golden/)
(mtmd's encoder rows of both images, F32 [rows, 5,120]), each with its
`provenance.json`.

## Bounds

[bounds.json](bounds.json) (SHA-256
`1960b55c13f69cac6d272795db0dc11c0bc293eda7c67dc4c052680f06babf7a`), written
from the table above before the first native run; the native test prints
that hash first. Twice mtmd's worst spread (slice I3's rule): mean |Δnll| ≤
0.203, p99 ≤ 1.976, top-32 mean ≤ 1.523, p99 ≤ 7.693, at most 8 hard
mismatches, over the 47 rows the native arms teacher-force (positions
475–521, after the second image and 8 text rows). The control with the
placeholder's token rows in place of the injected rows must exceed the
mean bound; transposed grids are reported.

## Native runs

Job `p3b1-b1` on `spark-b` (GB10), `mrope_gpu_test`
(`tests/unit/mrope_gpu_test.cc`) on this slice's worktree (uncommitted,
base `88176ed6`); the test printed the bounds' SHA-256 above. One server of
the re-imported artifact, set up for injected rows (the diagnostic); each
arm on fresh branches: the prompt's first 475 rows (both images at their
grids, mtmd's encoder rows injected) as a media prompt through
`Llm::Branch::BeginMediaPrompt`, then the 47 remaining rows teacher-forced
through decode steps (each carrying the images' shift: (14 - 154) + (20 -
300), so cell c rotates at c - 420, as mtmd's n_past), scored against
mtmd's golden.

| Arm (47 rows) | mean / p99 \|Δnll\| | top-32 mean / p99 | agree / near ties / hard | verdict |
| --- | --- | --- | --- | --- |
| default prompt chunk, decode alone | 0.0929 / 1.093 | 0.804 / 4.253 | 47 / 0 / 0 | pass |
| default chunk, decode joined with a decoding text peer (its map empty) | 0.0889 / 0.815 | 0.687 / 2.552 | 47 / 0 / 0 | pass |
| 64-row prompt chunks (the images split across chunks), alone | 0.0883 / 1.343 | 0.828 / 4.997 | 47 / 0 / 0 | pass |
| 64-row chunks, joined | 0.1040 / 1.714 | 0.800 / 4.310 | 47 / 0 / 0 | pass |
| the joined arm again at the same composition | bit-equal | | | pass |
| a media span without a grid | refused before any work ("this model places media rows by their grid…") | | | pass |
| control: the placeholder's token rows (must exceed mean 0.203) | 1.021 / 6.329 | 6.895 / 20.72 | 32 / 0 / 15 | pass (exceeds) |
| control: transposed grids (reported) | 0.1123 / 1.168 | 0.965 / 6.728 | 47 / 0 / 0 | reported |
| control: flat grids, each image one row of its rows (reported) | 0.0911 / 1.599 | 1.616 / 14.60 | 45 / 0 / 2 | reported (outside the top-32 p99 bound) |

**What the bounds do and do not show.** A first native run (`p3b1-gpu1`
to `p3b1-gpu3` on `spark`) had a bug: the prompt's own reuse step cleared
the branch's rotary map (`Llm::Clear` released it), so every row took its
cell as its position in every section, the pre-slice behaviour. That run
also passed the bounds (alone: mean 0.102, top-32 mean 1.392 / p99 5.939),
and its transposed and flat controls were bit-equal to it, which is how the
bug was found. The bounds, twice mtmd's own spread, therefore do not
separate grid placement from sequential positions on this prompt: the
injected rows dominate (the token-row control is ten times the bound). The
evidence that the grids are placed as the reference places them is:
exact positions (`injected_rows_test`: the transformers golden, the staging
writer; `engine_llm_test` `GridsPlaceMediaRowsAndShiftLaterSteps`: the
runtime's prompt chunks and decode steps stage the grid's and the shift's
positions on the fake backend; `llamacpp_mtmd_mrope` checks mtmd places
the same raster rule), the IMROPE rotation (`ggml_ext_ops_test`,
`qwen38_fast_test` `QsaPrepNormalizesAndRotates` with distinct sections),
and here the fixed run's agreement improving over the sequential one at
every statistic (top-32 mean 0.80 against 1.39, p99 4.25 against 5.94),
with the flat-grid control outside the top-32 bound.

### The placement gate (prereg-placement.json)

The bounds above do not separate grid placement from sequential positions,
so a second statistic was registered before the next run
([prereg-placement.json](prereg-placement.json), SHA-256
`8a8b036bc22c6e4de8b2cb3599cb3b417206025e8c16bc0d2962aeb5916192fa`, which
the test prints): the top-32 mean must be at most 1.5 times mtmd's worst
top-32 mean (1.142) for every placed arm, and must exceed it for the
cell-positions controls (a test-only switch, `LlmTestAccess::DropRotary`,
drops the branch's map once the prompt opens: the bug's behaviour) and the
flat-grid control. **It is not blind:** the factor was chosen after the
pre-fix runs (every position a cell) and the fixed run above were seen; the
file says so. Job `p3b1-gpu` on `spark-b` (the rebased tree,
`bc70951b` plus this slice, the re-imported published artifact `d8810caf…`):

| Arm | top-32 mean | gate (≤ 1.142 placed, > 1.142 controls) |
| --- | --- | --- |
| default chunk, alone / joined | 0.804 / 0.687 | pass / pass |
| 64-row chunks, alone / joined | 0.828 / 0.800 | pass / pass |
| control: cell positions, default chunk alone / joined | 1.392 / 1.378 | fails it, as required |
| control: cell positions, 64-row chunks | 1.363 | fails it, as required |
| control: flat grids | 1.616 | fails it, as required |
| control: transposed grids (reported) | 0.965 | (reported) |

Every other statistic of every arm is as in the table above (bit-equal
reruns); the switch's arms reproduce the pre-fix runs' numbers exactly,
which confirms it reproduces the bug. The gate separates placement from
cell positions by 0.53-0.71 in the top-32 mean, not by orders of
magnitude: it shows that the placement matters to quality on this prompt.
That it is mtmd's placement rests on the exact-position tests
(`injected_rows_test` against transformers' `get_rope_index` value for
value; `engine_llm_test` `GridsPlaceMediaRowsAndShiftLaterSteps`: two
images, a grid split by a chunk boundary, decode, and a reused prefix
ending after the first image, each staged position against the rule
written out) and on `llamacpp_mtmd_mrope`'s check that mtmd places its rows
by the same raster rule.

## Text steps after the change (S3 and D-085's coarse check)

A re-imported qwen35-family target's text steps stage the four-section
positions input and rotate NEOX at its first section.

- **Same kernels.** Job `p3b1-gpu3` on `spark-b`: `llmp-runtime --debug-plans
  chat` (one short text turn: a prefill and six decode steps) with main's
  runtime (`bc70951b`, refbuild) on the published `9bdf990c…` and with
  this slice's runtime on `d8810caf…`. The plans' implementation names
  form the same multiset (32 kinds, among them `ggml.rope.neox` ×94 and
  `ggml.rope_set_rows.fused` ×96; the 27B's attention takes no fused
  norm-rope kernel either way).
- **Same speed (D-085's coarse check).** The same job, `speed_gate.py` with
  the dense family's protocol (`qwen25`: C1 and C4, 8K-class prompts, two
  ABBA blocks) through `--config-template` on Qwen3.8-27B Q4_K_M (context
  8,192, prompt chunks of 4,096, four slots), main's runtime and artifact
  against this slice's:

  | Metric | old | new | mean slowdown (2 blocks) |
  | --- | --- | --- | --- |
  | C1 prefill_s | 6.967 | 6.957 | -0.14% |
  | C1 decode tok/s | 11.072 | 11.076 | -0.04% |
  | C4 prefill_s | 26.532 | 26.565 | +0.12% |
  | C4 decode tok/s | 36.418 | 36.390 | +0.08% |
  | C4 wall tok/s | 12.663 | 12.648 | +0.12% |

  Every difference is inside 0.15%, far under D-085's 10%. The tool marks
  the comparison INVALID only because the dense family's protocol expects
  no reused prompt tokens and both arms reuse the same 42 template tokens
  (`template_prefix_tokens` is 0 for that family): the arms paid the same
  work. This is the coarse check, not M3.6's 1% gate.
