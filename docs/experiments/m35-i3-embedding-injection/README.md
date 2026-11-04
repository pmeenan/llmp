<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 I3: embedding injection into the LLM prefill graph (Gemma 3 4B QAT)

Slice I3 of the M3.5 completion run: an encoder's rows enter a prompt's
prefill steps in place of their placeholder tokens' embeddings, its rows
attend to one another bidirectionally, prefix reuse is keyed by the media's
digest, and injected and token prompts join one wave
([engine.md, "Injected rows"](../../engine.md#injected-rows)). This report
records the reference, its own spread, the bounds written from it before the
first native run, and the native runs.

## Inputs and pins

| Item | Identity |
| --- | --- |
| Checkpoint | `ggml-org/gemma-3-4b-it-qat-GGUF@bbcac0d065076c47042838c0675c602411b0dd4c`: `gemma-3-4b-it-qat-Q4_0.gguf` (the text model) and `mmproj-model-f16-4B.gguf` (llama.cpp's vision tower and projector), from the archive |
| Artifact | the published v1 `gemma3` (tests/unit/data/v1_frozen/v1-ids.json) |
| Image | [`inputs/shapes.png`](inputs/shapes.png), 448×336, drawn by a fixed rule (`gemma3_mtmd_golden.py image`: a red circle, a blue square and a green triangle on white), SHA-256 `3bfe6bff…` |
| Prompt | [`inputs/prompt.txt`](inputs/prompt.txt) (Gemma's chat turns around mtmd's media marker and a teacher-forced answer), SHA-256 `7a2d3758…`; tokenized by mtmd into 5 text rows, the image's 256 rows and 52 text rows (313) |
| Reference | `llmp-llamacpp-reference:20261103` (`sha256:026eefe0…`), llama.cpp v0.6.0 `d8123504`; [`llamacpp_mtmd.cc`](../../../tools/reference/llamacpp_mtmd.cc) (SHA-256 `8efd6edb…`, built with the pinned SDK against the release's `llama.h`, `mtmd.h` and `mtmd-helper.h` from its authenticated source archive, binary `79188d57…`): `mtmd_tokenize`, `mtmd_encode_chunk` (the encoder's rows, dumped), `mtmd_helper_decode_image_chunk` (the helper `mtmd_helper_eval_chunks` uses: Gemma 3's image rows are decoded as one non-causal ubatch, `mtmd_decode_use_non_causal`), text chunks with logits at every row |
| Generator | [`gemma3_mtmd_golden.py`](../../../tools/reference/gemma3_mtmd_golden.py) through [`gemma3_mtmd_golden.sh`](../../../tools/reference/gemma3_mtmd_golden.sh) (`compile`, `run`, `pack`, `variance`); golden [`golden/gemma3_mtmd.safetensors`](golden/) with its `provenance.json` |

What llama.cpp does that the engine must match (read in the pinned source):
the image's rows are raw projector outputs (`build_inp_embd` scales only token
rows by √width), at sequential positions (Gemma 3 is not M-RoPE), and the
image ubatch is non-causal with the sliding window still applied on positions
(`LLAMA_NON_CAUSAL_TYPE_ALL`, `llama-kv-cache.cpp` `set_input_kq_mask`).

## The reference's own spread (before any native run)

Job `i3-ref1` on `spark-b`: six runs of the same prompt, image and encoder
rows (bit-equal in every run). Per scored row: |target log-probability
difference|, the largest |log-probability difference| over the golden run's
top 32, greedy mismatches (near ties within 0.05 nats separated); 55 scored
rows (4 before the image, 51 after).

| Run vs the golden (`on512`: flash attention on, text decodes of 512) | mean / p99 / max \|Δnll\| | top-32 mean / p99 | hard / near ties |
| --- | --- | --- | --- |
| `on512b` (a repeat) | 0 / 0 / 0 | 0 / 0 | 0 / 0 |
| `off512` (flash attention off) | 0.0642 / 0.428 / 0.713 | 0.333 / 0.859 | 2 / 1 |
| `on16` (text decodes of 16) | 0.0579 / 0.355 / 0.941 | 0.273 / 0.696 | 0 / 1 |
| `off16` | 0.0674 / 0.428 / 0.713 | 0.364 / 1.109 | 2 / 1 |
| `on7` (text decodes of 7) | 0.0757 / 0.424 / 0.572 | 0.444 / 1.129 | 3 / 0 |

([variance/llamacpp.json](variance/llamacpp.json))

## Bounds

[bounds.json](bounds.json) (SHA-256
`558f54b4b2dc4f5f417e6516cc7fb3fbdda9d7930f378e182d149ad4d96b110c`), written
from the table above before the first native run; every native job prints
that hash first. Over the 51 rows after the image (the 4 before it hold no
injected row): mean |Δnll| ≤ 0.152, p99 ≤ 0.855, top-32 mean ≤ 0.889, p99 ≤
2.26, at most 6 hard mismatches (twice llama.cpp's worst spread), for each
native geometry against the golden and for joined prompts against the same
prompts alone. A control without the injected rows (the placeholder's token
rows) must fail the solo mean bound.

## Native runs

Jobs `i3-gpu2` and, on the final tree, `i3-gpu4` (identical numbers) on `spark-b` (GB10), `injected_rows_gpu_test`
(`tests/unit/injected_rows_gpu_test.cc`) on this slice's worktree
(uncommitted, base `6c68560f`); the job's first step printed the bounds'
SHA-256 above, and the test printed it again. One runner of two slots, the
published v1 `gemma3` artifact, the golden's 256 encoder rows injected at the
image's rows and those rows bidirectional; each scenario on fresh slots.

| Scenario (51 rows after the image) | mean / p99 \|Δnll\| | top-32 mean / p99 | greedy agree / near ties / hard | verdict |
| --- | --- | --- | --- | --- |
| One chunk (313 rows) vs llama.cpp | 0.0744 / 0.803 | 0.401 / 1.069 | 50 / 0 / 1 | pass |
| Two chunks (the image the first's last rows) vs llama.cpp | 0.0751 / 0.843 | 0.369 / 0.974 | 49 / 0 / 2 | pass |
| Joined with a 313-row token prompt in one step, vs llama.cpp | 0.0641 / 0.715 | 0.379 / 0.914 | 49 / 0 / 2 | pass |
| … the image prompt joined vs alone | 0.0334 / 0.353 | 0.259 / 1.718 | 50 / 1 / 0 | pass |
| … the token prompt joined vs alone | 0.0078 / 0.176 | 0.207 / 0.508 | 51 / 0 / 0 | pass |
| Control: no injection (the placeholder's token rows) | 1.831 / 12.64 | 8.66 / 23.15 | 38 / 0 / 13 | fails the bounds, as required |
| Control: the image rows causal | 0.289 / 3.011 | 1.93 / 9.68 | 48 / 0 / 3 | reported (outside the bounds) |
| A 128-row chunk under the 256-row image span | refused before any work ("wider than a chunk") | | | pass |

Every native geometry lies within llama.cpp's own spread of its settings
(the one-chunk mean 0.074 against its 0.058–0.076), and the joined step
changes neither prompt beyond it. The no-injection control fails the solo
bounds by far (mean 1.83 against 0.152). The causal control was reported, not
bounded, under v1. Its mean (0.289) is about twice the solo bound and four
times the native mean, so a total loss of the span mask is caught, but a
partial one (a span end a row short) might not be.

### v2: after the review (bounds-v2.json)

[bounds-v2.json](bounds-v2.json) (SHA-256
`8474028eb78467303f04fa7220a0136f184d8ecd4c207051a382d594324fef77`) keeps v1's
solo and batched bounds unchanged and adds two things. The causal control
must exceed the solo mean bound, 0.152. That bound was registered after v1's
0.289 had been seen; it is the solo bound, not tuned to that value. v2 also
adds a geometry with the image as a later chunk's first rows (split at
`image_first`, past 5). Job `i3-gpu5` on `spark-b` ran the merged tree (main
`6fc72ab8` plus this slice) and printed both files' hashes first.

| Scenario | mean / p99 \|Δnll\| | top-32 mean / p99 | agree / ties / hard | verdict |
| --- | --- | --- | --- | --- |
| One chunk vs llama.cpp | 0.0744 / 0.803 | 0.401 / 1.069 | 50 / 0 / 1 | pass |
| Two chunks split at the image's end | 0.0751 / 0.843 | 0.369 / 0.974 | 49 / 0 / 2 | pass |
| Two chunks split at the image's start (past 5) | 0.0542 / 0.848 | 0.265 / 0.938 | 50 / 1 / 0 | pass |
| Joined: the image prompt vs llama.cpp, vs alone; the token prompt vs alone | as v1 | | | pass |
| Control: causal image rows (must exceed 0.152) | 0.289 / 3.011 | 1.93 / 9.68 | 48 / 0 / 3 | pass (exceeds) |
| Control: no injection (must exceed 0.152) | 1.831 / 12.64 | 8.66 / 23.15 | 38 / 0 / 13 | pass (exceeds) |
| The encoder's rows from a device port, alternating with host values over one plan (1 capture, 4 replays) | bit-equal to the host run, every row of every run | | | pass |

The device port costs nothing measurable. Its rows are copied device-to-host
into the input staging before the step's input copies, so a captured graph
stays valid. The one-chunk step's wall time was 71.5–72.0 ms from host values
and 71.2–73.0 ms from the port (three runs each, after the first eager run
of 118.7 ms).

**Wide spans (RE-036's exception).** Job `i3-gpu6`, run after the second
review on the final tree. It used a synthetic 1,025-row span (the golden's
256 encoder rows repeated) inside the prompt's text, 1,082 rows in all, at
2,048 rows a chunk. One 1,082-row chunk (≥1,024 rows and not a multiple of 8)
ran on the GB10, and every logit was finite. Against the same rows split at
1,032, its last 49 scored rows came within the batched bounds: mean |Δnll|
0.041, p99 0.399, top-32 mean 0.283 / p99 0.944, no hard mismatches. The
earlier scenarios gave the same numbers as `i3-gpu5`.

## M-RoPE

Gemma 3 is not M-RoPE, so its golden cannot exercise it. The per-row rotary
positions are checked against transformers instead
([`../m35-i3-mrope/golden`](../m35-i3-mrope/golden/), generator
[`mrope_golden.py`](../../../tools/reference/mrope_golden.py) in
`llmp-hf-reference:20261103`, job `i3-mrope2`): `engine::GridPositions` and
`TextPositions` (an image's grid only: `t != 1` is refused) reproduce Qwen2-VL's `get_rope_index` for text, a 1×6×8 patch
grid merged 2×2 and text (and its delta, −8), and the reference executor's
`kRope` `kMulti` and `kInterleavedMulti` at those positions equal
`Qwen2VLRotaryEmbedding` and `Qwen3VLTextRotaryEmbedding` with
`apply_rotary_pos_emb` within 1e-5 (`injected_rows_test`). These are helper and rotation checks: no
model's step reads `SegmentWork::rope_positions` yet, and no runtime entry
passes rotary positions: decoding after an image whose rotary positions
are not sequential needs the slot's rotary offset carried, which is owed with
the first M-RoPE family.
