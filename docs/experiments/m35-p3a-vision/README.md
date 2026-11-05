<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 P3a: vision encoders (Gemma 3 4B SigLIP)

Slice P3a's first tower: Gemma 3's SigLIP vision encoder, imported from the
archived GGUF mmproj and run by the engine as an encoder stage of shared
components ([engine-components.md, "Vision encoders"](../../engine-components.md#vision-encoders)),
its rows injected into the served Gemma 3 4B QAT's prompt
([engine.md, "Injected rows"](../../engine.md#injected-rows)). This report
records the inputs, the references, their own spread, the bounds written
from it before the first native run, and the native runs.

## Inputs and pins

| Item | Identity |
| --- | --- |
| Checkpoint | `ggml-org/gemma-3-4b-it-qat-GGUF@bbcac0d065076c47042838c0675c602411b0dd4c`: `mmproj-model-f16-4B.gguf` (the tower, SHA-256 `c5271cab…`) and `gemma-3-4b-it-qat-Q4_0.gguf` (the text model), from the archive |
| Artifacts | the tower `585bf93d…` (re-imported after the S6 unify onto `norm.layer`; first `367bfc52…`) (`llmp import` of the mmproj by the `clip` mapping, v1), the published v1 `gemma3` (`e6174d3a…`) |
| Images | [`inputs/`](inputs/): `shapes.png` (slice I3's), `tall.png`, `wide.png`, `small.png`, `alpha.png`, `gray.png`, `palette.png` (drawn by fixed rules: [`vision_preprocess_golden.py`](../../../tools/reference/vision_preprocess_golden.py) `images`) and `photo.jpg` (Pillow quality 90); SHA-256s in the goldens' provenance |
| Prompt | [`inputs/two-images.txt`](inputs/two-images.txt): Gemma's chat turns around two media markers (`shapes.png`, `photo.jpg`) and a teacher-forced answer; mtmd tokenizes it into 11 text rows, 256 image rows, 3 text rows, 256 image rows and 51 text rows (577) |
| Decoder | stb_image v2.30 (`third_party/sources.lock.json` `stb`, commit `013ac3be`), byte-identical to the reference build's `vendor/stb/stb_image.h` |

## References

- **Preprocessing: Pillow 12.3.0** in `llmp-hf-reference:20261103`
  ([`vision_preprocess_golden.py`](../../../tools/reference/vision_preprocess_golden.py)
  through [`vision_preprocess_golden.sh`](../../../tools/reference/vision_preprocess_golden.sh);
  golden [`golden/vision_preprocess.json`](golden/)). llama.cpp mtmd's
  resize (`tools/mtmd/mtmd-image.cpp` `resize_pillow`) is a port of
  Pillow's `ImagingResample`; Gemma 3's mtmd preprocessor resizes bilinearly
  to 896 keeping the aspect ratio (`PAD_CEIL`, black), which the generator
  reproduces with Pillow (`Image.resize`) and mtmd's float32 scale rule.
  Note: transformers' Gemma 3 processor stretches to 896 x 896 instead; the
  pinned reference here is mtmd's.
- **Encoder rows and image-prompt scores: llama.cpp mtmd**, v0.6.0
  `d8123504`, in `llmp-llamacpp-reference:20261103` (`sha256:026eefe0…`):
  [`llamacpp_mtmd_vision.cc`](../../../tools/reference/llamacpp_mtmd_vision.cc)
  (several images; the encoder's flash attention and backend selectable)
  through [`vision_mtmd_golden.py`](../../../tools/reference/vision_mtmd_golden.py)
  and [`vision_mtmd_golden.sh`](../../../tools/reference/vision_mtmd_golden.sh).
  Goldens: encoder rows of `photo.jpg` and `tall.png`
  ([`../m35-p3a-gemma3-encoder/golden/`](../m35-p3a-gemma3-encoder/golden/);
  `shapes.png`'s are slice I3's golden), and the two-image prompt's
  teacher-forced scores ([`../m35-p3a-gemma3-logits/golden/`](../m35-p3a-gemma3-logits/golden/)).

## mtmd's own spread (before any native run)

Job `p3a-ref1` (and `p3a-encvar` for the encoder comparison) on `spark-b`.

Encoder rows, against the golden run (GPU, encoder flash attention auto),
per image `photo.jpg` / `tall.png`
([variance/gemma3-encoder.json](variance/gemma3-encoder.json)):

| Run | max \|Δ\| | relative RMS | least row cosine |
| --- | --- | --- | --- |
| repeat, and flash attention on | 0 / 0 | 0 / 0 | 1 / 1 |
| flash attention off | 1.703 / 2.359 | 0.0406 / 0.0388 | 0.99233 / 0.98829 |
| CPU backend | 1.626 / 2.171 | 0.0402 / 0.0397 | 0.99337 / 0.98621 |

(The rows' RMS is 1.29 / 1.33.) Teacher-forced scores of the two-image
prompt, 62 scored rows, against the golden run (text flash attention on,
decodes of 512) ([variance/gemma3-logits.json](variance/gemma3-logits.json)):

| Run | mean / p99 / max \|Δnll\| | top-32 mean / p99 | hard / near ties |
| --- | --- | --- | --- |
| repeat | 0 / 0 / 0 | 0 / 0 | 0 / 0 |
| flash attention off | 0.0835 / 0.432 / 0.630 | 0.301 / 0.932 | 2 / 0 |
| decodes of 16 | 0.0697 / 0.542 / 1.388 | 0.218 / 0.612 | 0 / 1 |
| off, decodes of 16 | 0.0832 / 0.432 / 0.747 | 0.314 / 1.002 | 1 / 0 |
| decodes of 7 | 0.162 / 0.750 / 2.414 | 0.591 / 1.346 | 4 / 0 |

## Bounds

[bounds-gemma3.json](bounds-gemma3.json) (SHA-256
`5294cd74b288b50f5f565a4b47d2ebd6e2217c6f04ff12d7e3511d6531fb1386`), written
from the tables above before the first native run, twice mtmd's worst
spread (slice I3's rule): encoder relative RMS ≤ 0.0811, least row cosine
≥ 0.97242, max \|Δ\| ≤ 4.719; scores mean \|Δnll\| ≤ 0.324, p99 ≤ 1.500,
top-32 mean ≤ 1.181, p99 ≤ 2.692, at most 8 hard mismatches. The control
without the tower's rows (the placeholders' token rows) must exceed the
mean bound. Every native job prints the file's hash first.

## Native runs (v1: failed)

Job `p3a-gpu4` on `spark-b` (GB10), `vision_encoder_gpu_test` on this
slice's worktree (uncommitted, merged onto main `1cfe37a2`); the job's first
step printed the bounds' SHA-256 above, and each test printed it again. The
tower is the imported artifact `367bfc52…` run by the composite runner's
typed executor; the scores inject its rows into the published v1 `gemma3`
through `Llm::Branch::BeginMediaPrompt` (prompt chunks of 512 rows).

| Encoder rows vs mtmd | max \|Δ\| | relative RMS | least row cosine | verdict |
| --- | --- | --- | --- | --- |
| `photo.jpg` (batched with the others) | 1.367 | 0.0405 | 0.99224 | pass |
| `tall.png` | 1.328 | 0.0408 | 0.98382 | pass |
| `shapes.png` (against slice I3's golden) | 2.598 | 0.0509 | 0.97086 | **fails** the cosine bound (0.97242) |
| each image alone vs the three batched | 0 | 0 | 1 | bit-equal |

| Two-image prompt scores (62 rows) | mean / p99 \|Δnll\| | top-32 mean / p99 | agree / ties / hard | verdict |
| --- | --- | --- | --- | --- |
| the tower's rows injected | 0.170 / 0.915 | 0.735 / 2.694 | 55 / 1 / 6 | **fails** the top-32 p99 bound (2.692) |
| control: no rows (the placeholders' tokens) | 1.649 / 8.083 | | 25 hard | exceeds the mean bound, as required |

The tower's distance from mtmd's golden run is the size of mtmd's own
spread between its encoder settings (relative RMS 0.04: flash attention on
against off, GPU against CPU), but two of the pre-registered bounds fail,
`shapes.png`'s least row cosine by 0.0016 and the scores' top-32 p99 by
0.002. They are failures under this registration; no bound was changed.
Not yet known: which reference setting the native tower is nearest (its
attention runs F32 inputs; mtmd's encoder flash attention "auto" ran
on). That comparison, and any new registration it justifies, needs a new
run.

## v2: the golden was mtmd's outlier

**Order of events** (job logs on spark-b): `p3a-gpu4` (v1 fails, 17:21);
`p3a-cmp1` (17:25–17:32) dumped the native rows and scores; `p3a-cmp2`
(17:32) compared them against every mtmd geometry; `p3a-ref2` (to 17:54)
added the encoder-off scoring runs; then `bounds_v2.py` wrote
`bounds-gemma3-v2.json` (17:55) from the mtmd-only pairs, and `p3a-gpu5`
printed its hash first (17:59) and passed. v2 was therefore registered
after native's distances were known: a post-hoc re-registration, which the
orchestrator accepted explicitly (2026-11-04), not a blind one. Beside it the
test asserts a strict check ([bounds-gemma3-f32.json](bounds-gemma3-f32.json),
SHA-256 `69acbc43…`): twice mtmd's F32-only spread (flash attention off
against CPU), relative RMS ≤ 0.0392 and least row cosine ≥ 0.98137, against
the flash-attention-off golden; native is 0.010 / 0.016 / 0.019 and
0.9995 / 0.9909 / 0.9948. v1's real defect was coverage: its variance
measured photo and tall only, while shapes.png has mtmd's largest spread.

[compare.py](compare.py) scored every geometry against every other
(job `p3a-cmp1` ran mtmd's encoder over all three images with flash attention
auto/on, off and on the CPU, and dumped the native rows and scores with the
test's `LLMP_TEST_VISION_DUMP` diagnostic; `p3a-ref2` added four scoring runs
with the encoder's flash attention off; `p3a-cmp2` compared;
[variance/gemma3-compare-encoder.json](variance/gemma3-compare-encoder.json),
[variance/gemma3-compare-logits.json](variance/gemma3-compare-logits.json)).

| Encoder rows, relative RMS (photo / tall / shapes) | |
| --- | --- |
| mtmd flash attention on vs off, vs CPU | 0.041 / 0.039 / 0.048; 0.040 / 0.040 / 0.048 |
| mtmd flash attention off vs CPU | 0.013 / 0.019 / 0.020 |
| native vs mtmd off; vs CPU; vs on | 0.010 / 0.016 / 0.019; 0.014 / 0.019 / 0.020; 0.040 / 0.041 / 0.051 |

The F16 flash-attention encoder (v1's golden) is the outlier; the native
tower (F32 attention) sits with mtmd's F32 geometries. Over the nine mtmd
scoring geometries mtmd's worst pair has mean |Δnll| 0.236; native's worst
against any of them 0.213.

[bounds-gemma3-v2.json](bounds-gemma3-v2.json) (SHA-256
`db1e76943eddd3a4f8387e3dec287894dfda577124cbac9551f5d0423cbcb2a7`), written
by [bounds_v2.py](bounds_v2.py) from the mtmd-only pairs before the v2 native
run: twice mtmd's worst spread over all its geometries, governed against the
median ones, the encoder's flash attention off (golden
[`../m35-p3a-gemma3-encoder-v2/`](../m35-p3a-gemma3-encoder-v2/golden/), all
three images) and the scores with it off and text decodes of 16
([`../m35-p3a-gemma3-logits-v2/`](../m35-p3a-gemma3-logits-v2/golden/)):
encoder relative RMS ≤ 0.0960, least row cosine ≥ 0.95598, max |Δ| ≤ 7.40;
scores mean ≤ 0.473, p99 ≤ 3.05, top-32 mean ≤ 1.49, p99 ≤ 4.09, at most 12
hard mismatches. Looser than v1, because mtmd's own spread over all its
geometries includes the flash-attention encoder.

Job `p3a-gpu5` (spark-b, main `1cfe37a2` plus this slice) printed the three
files' hashes first; both tests pass. Native against the median geometries
(the same binary's dump, `p3a-cmp1`): rows relative RMS 0.010 / 0.016 /
0.019, least cosine 0.9995 / 0.9909 / 0.9948; scores mean |Δnll| 0.140, p99
0.816, top-32 mean 0.637, p99 2.80, 4 hard mismatches; the no-rows control
mean 1.649. v1's failure stays recorded above.

## P3a-2: served through the chat route (D-129)

`VisionLlm` (`runtime/engine_vision.h`) serves `[models.gemma3v]` with
`artifact` the published v1 `gemma3` and `encoder` the tower, now
`f8a1a48e…` (re-imported: `image.input` carries the wrap text,
`media_begin`/`media_end`, mtmd's `<start_of_image>`/`<end_of_image>` for
`gemma3`; spec SHA-256 `0990acbb…`, the approval updated; same tensors and
inventory), at Gemma 3's default chunk of 128 rows (its media chunk raised
to the image's 256). Test: `tests/unit/vision_serving_gpu_test.cc`.

**The gate (the same pre-registered v2 bounds; no new registration).**
What it covers, in production code: the request body as each route's
client sends it, parsed by the route's own parser (OpenAI chat with
`image_url` data URLs, `api::ParseChatRequest`; Anthropic messages with
base64 image sources, `api::ParseMessagesRequest`), rendered and bounded
by `service_detail::PrepareChat`, fitted by `service_detail::FitChatImages`
(the serial and cohort paths' host fit), encoded by `VisionLlm::Encode`,
and injected by `Llm::Branch::BeginMediaPrompt`, scored teacher-forced on
the branch. Not covered by it: the cohort's copy of the encoded rows into
its sessions (`EncodePendingMedia`, `WorkPrompt`), checked by the cohort's
exact self-consistency tests below. On both routes the rendered tokens
equal mtmd's golden ids at every text position (the conversation ends with
a user turn after mtmd's prompt, which is its rendering's prefix), each
image's 256 rows where mtmd put them, the turn boundaries at turn starts
and outside the images. Scores (62 rows; bounds 0.473 / 3.05, 1.49 / 4.09,
12 hard):

| Route | mean / p99 \|Δnll\| | top-32 mean / p99 | agree / hard | verdict |
| --- | --- | --- | --- | --- |
| OpenAI chat | 0.122 / 0.708 | 0.668 / 2.085 | 60 / 2 | pass |
| Anthropic messages | 0.122 / 0.708 | 0.668 / 2.085 | 60 / 2 | pass |
| control: no rows | 2.520 / 11.2 | | 25 hard | exceeds the mean bound, as required |

P3a's `VisionEncoderGpu` on the re-imported tower: rows relative RMS
0.0104 / 0.0160 / 0.0186 (photo / tall / shapes), least cosine 0.9995 /
0.9909 / 0.9948; both P3a tests pass.

**Intake (review B1).** A vision LLM's images cost exactly the encoder's
rows each (`chat::DeriveFixedImageIntakeBounds`), not the patch-grid
estimate, and their pixels are bounded by the request memory their decode
needs: each decode's whole peak is planned from the header
(`chat::PlanImageDecode`); a peak the request memory cannot hold is a
memory refusal (503, or 413 past the whole pool), and the peak is charged
to the request memory while the image decodes and fits
(`service_detail::FitChatImages`). A 4032x3024 phone JPEG and three
1920x1080 screenshots at context 4,096 are taken and answered
([`inputs/large.jpg`, `screen1-3.png`](inputs/), drawn by
`vision_preprocess_golden.sh large`).

**Encoding under a cohort (review S1).** One image is one invocation of
the encoder's first geometry. While a cohort's lease is open, an encoding
runs beneath it: each typed stage's lease is its closure plus the LLM's
request closure (`StagedExecution::Run`'s `keep`, `TryRefreshRequest`), so
a decoding peer's state stays leased (tested). Not tested (reasoned from
the code only): a refusal for room is clean (at the encoder's one stage the
cohort's lease is left unchanged; at a later stage of a multi-stage encoder
it would be the previous stage's closure with the kept one, a superset),
the reclaim order frees the encoder's bytes and it runs once more, else
its members fail alone with `503`; on the serial path the same relief runs
only when the encoder's own request was refused for room
(`WorkError::kOverBudget`, `PagedNode::BeginRequest`'s `over_budget`), and
any other failure is answered as it is with nothing evicted. No test forces
the budget refusal.

**Batching, reuse, swap, cancellation, hangs (exact).** An image prompt's
logits joined in one prompt wave with either of two other image prompts of
its layout are bit-equal, and beside either of two text prompts of its
length bit-equal too; through the cohort an image request and a text
request each answer what they answer alone, and an image request that
joins while its peer is already decoding leaves both answers unchanged
(encoded beneath the cohort's lease). A follow-up turn reuses the whole
first turn, its image's rows included (275-token prompt, 298 reused):
branch choice compares the images' media keys, and a vision LLM's images
no longer scope the prefix cache (their keys do). A swap to Llama 3.2 1B
and back gives bit-equal logits. A cancellation after the first image's
invocation ran stops before the next, and the next encoding is exact; a
serial request cancelled after one prefill chunk leaves the next exact. A
hung encoding (its weight reads held, the node's patience cancelling it)
is recovered through rung 2 on the serial path and in a cohort (`503`),
and the next request is exact.

**OpenAI SDK, unmodified.** `llmp-runtime` serving `gemma3v` on loopback,
the SDK 3.42.0 (in `llmp-vllm-reference:20261103`) running
[`openai_vision_check.py`](../../../tools/clients/openai_vision_check.py):
two images and text, greedy, non-streamed then streamed (equal); job and
counts in the slice's handoff.

**One timing line (review R2-N5; one sample, not a measurement protocol).**
Job `p3a2-s2`: with three images pending beside a decoding peer, the
cohort's longest unit (the three encoder invocations and the unit after
them, in one `Advance`) took 2.678 s; the peer's decode waits for it.

**Not done here.** The rows reach the prompt through the host, not a
device port (engine-components.md, "Vision encoders"). An image prompt's
span-aligned chunks join a text prompt's only where the chunks are equal
(Gemma 3 joins equal chunks only). Speed of image prompts is not measured.
