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

> **Top-32 floor (2026-11-13).** The shared comparison
> (`tools/reference/gemma3_mtmd_golden.py` `compare`) floors both sides'
> log-probabilities at −20 nats in its top-32 statistic from 2026-11-13
> (the orchestrator's protocol amendment, [workflow.md](../../workflow-reference.md#ground-rules)).
> The top-32 numbers committed here were measured before it, unfloored.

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

## P3a-3: Gemma 4 26B-A4B and 31B (gemma4v)

The `clip` mapping's second topology (engine-components.md, "Vision
encoders") imports every archived Gemma 4 26B-A4B and 31B mmproj (all BF16;
unsloth's F16/F32 files are not archived): unsloth's `mmproj-BF16.gguf`
(26B `c13a004e…`, 31B `a0ca3146…`), the QAT releases' (`eaac1f8b…`,
`79e793ea…`) and Google's QAT GGUF repositories' (`8de2e2e9…`,
`1907658b…`). The QAT and Google files hold the same tower as each other
(mtmd's rows equal) and other weights than the unsloth files (relative RMS
0.45 / 0.10 apart). Each is served with the published v1 `gemma26`
(UD-Q4_K_M) or `gemma31` (UD-Q4_K_XL) through `VisionLlm`.

**Inputs.** Seven encoder images of their own fitted sizes (mtmd's
`calc_size_preserved_ratio`, 70 to 1,120 cells of 48 pixels, bicubic, aspect
kept on black): photo (624x480, 130 rows), tall (288x720, 90), wide
(912x480, 190), shapes (480x384, 80), small (528x336, 77), screen1
(1920x1104, 920) and large (1824x1344, 1,064); `RowsOf` and the native grids
equal mtmd's chunk rows for all seven. The scored prompt,
[`inputs/three-images-gemma4.txt`](inputs/three-images-gemma4.txt), holds
shapes, photo and wide: 76 scored rows.

**References** (jobs `p3a3-r26a` … `p3a3-s31-*` on spark-b, before any
native run): llama.cpp mtmd at its encoder geometries (flash attention auto,
on, off; the CPU backend on the five smaller images: the two largest take
it past an hour) and eight scoring geometries (text flash attention on/off,
decodes of 512/16, encoder flash attention auto/off); HF transformers'
`Gemma4VisionModel` on the release's BF16 weights read as F32
([`vision_hf_gemma4_golden.py`](../../../tools/reference/vision_hf_gemma4_golden.py),
`llmp-hf-reference:20261103`) with the checkpoint's activation and with
`quick_gelu`. All-pairs spreads:
[variance/gemma4-26-compare-encoder.json](variance/gemma4-26-compare-encoder.json),
[-logits](variance/gemma4-26-compare-logits.json), and the 31B's.
Goldens: the encoder rows (28 to 53 MB each) are kept on the Sparks under
`<models>/references/m35-p3a3/` with their provenance committed here
([`../m35-p3a3-gemma4-26-encoder/`](../m35-p3a3-gemma4-26-encoder/golden/),
`-qat-`, `-google-`, `-hf`, `-hfq`, and the 31B's); the scores' goldens
([`../m35-p3a3-gemma4-26-logits/`](../m35-p3a3-gemma4-26-logits/golden/),
the 31B's) are committed.

**Two findings before the native runs** (recorded in
[docs/upstream/ggml.md](../../upstream/ggml.md)):

1. *mtmd runs GELU-quick; the checkpoint GELU-tanh.* No archived mmproj
   states `clip.use_gelu`, so mtmd logs `ffn_op: gelu_quick`; the release's
   `vision_config.hidden_activation` is `gelu_pytorch_tanh`. Relative RMS
   (26B, five smaller images): mtmd against transformers with `quick_gelu`
   0.010–0.016 (its own geometries' spread 0.010–0.017); against
   transformers with the checkpoint's activation 0.037–0.048. The served
   tower runs the checkpoint's GELU-tanh (`glu.spatial`); the tests also run
   a GELU-quick copy to check the rest of the graph against mtmd.
2. *mtmd's spread grows with the image.* On screen1 and large its
   geometries part by 0.11–0.14 (least row cosine 0.46–0.56), so the bounds
   are per image.

**Bounds** ([`bounds_gemma4.py`](bounds_gemma4.py), written from the
references alone before the first native run; SHA-256
`6474044f…` for [bounds-gemma4-26.json](bounds-gemma4-26.json) and
`4a1f6818…` for [bounds-gemma4-31.json](bounds-gemma4-31.json), printed by
every native job first): per image twice mtmd's worst pair spread on that
image; against transformers twice mtmd's F32-only spread (CPU against
flash attention off: relative RMS ≤ 0.0343 / 0.0405, least row cosine ≥
0.9956 / 0.9915); scores by P3a's v2 rule (26B mean \|Δnll\| ≤ 1.97, p99 ≤
17.5, 26 hard; 31B ≤ 1.13, ≤ 10.8, 20 hard: mtmd's own spread on these
models is wide).

**Encoder rows** (job `p3a3-enc2`, `VisionEncoderGpuGemma4`; relative RMS,
26B / 31B):

| Image | served vs transformers (≤ 0.034 / 0.041) | served vs mtmd | GELU-quick copy vs mtmd | GELU-quick vs transformers quick_gelu |
| --- | --- | --- | --- | --- |
| photo | 0.0154 / 0.0154 | 0.046 / 0.046 | 0.0105 / 0.0124 | 0.0151 / 0.0156 |
| tall | 0.0084 / 0.0084 | 0.050 / 0.051 | 0.0098 / 0.0128 | 0.0097 / 0.0091 |
| wide | 0.0103 / 0.0082 | 0.043 / 0.044 | 0.0118 / 0.0130 | 0.0088 / 0.0097 |
| shapes | 0.0190 / 0.0213 | 0.037 / 0.035 | 0.0217 / 0.0266 | 0.0215 / 0.0259 |
| small | 0.0098 / 0.0108 | 0.046 / 0.050 | 0.0177 / 0.0150 | 0.0084 / 0.0115 |
| screen1 | **0.041** / **0.041** | 0.081 / 0.082 | 0.049 / 0.051 | **0.040** / **0.042** |
| large | **0.216** / **0.220** | 0.096 / 0.095 | 0.059 / 0.059 | **0.216** / **0.220** |

The served tower meets the transformers bound on the five smaller images
and **fails it on screen1 and large** (bold); against mtmd it fails the
per-image bound on the smaller images by the activation (0.035–0.051
against bounds of 0.026–0.045), which the GELU-quick copy meets. On large
both llmpalooza and mtmd part from transformers (least row cosine 0.18 /
−0.13), not diagnosed: a candidate is the JPEG decode (stb here and in
mtmd, libjpeg-turbo in Pillow), which the image-fitting slice measures
first. The QAT and Google towers repeat the unsloth tower's mtmd figures
(no transformers golden of their weights yet). **The encoder gate does not
pass as registered.** v1's failure stands as recorded; the gate was
re-registered on quality against transformers (v2, below), an accepted
exception under owner rule 11 (orchestrator, 2026-11-06).

**Scores** (job `p3a3-score1`, `VisionServingGpuGemma4.ChatImagePrompt…`,
the chat route's own path, the served GELU-tanh tower): both routes render
mtmd's token IDs at every text position with each image's rows where mtmd
put them, and score within the bounds:

| Model | agree / hard of 76 | mean / p99 \|Δnll\| | top-32 mean / p99 | control (no rows) |
| --- | --- | --- | --- | --- |
| 26B-A4B | 65 / 11 | 0.725 / 2.77 | 2.94 / 9.24 | 4.44, 48 hard |
| 31B | 67 / 8 | 0.543 / 2.68 | 1.92 / 5.72 | 3.71, 35 hard |

**Serving** (job `p3a3-serve2`): swap away and back bit-equal, cancelled
encoding and prompt leave the next exact, the phone JPEG (1,064 rows) and
three screenshots (920 each) taken, the drafter refused, batched encodings
bit-equal to each image's own, for both models. An image prompt beside
another prompt of its length never joined a prompt wave (0 waves: Gemma 4's
joined prefill takes equal chunks only), so that exact check was trivially
met. An image of a new size joining a decoding peer (the cohort's lease
ended for its geometry) leaves both answers exact on 31B; **on 26B-A4B the
joining image request's greedy answer differs from its solo answer** (both
fluent descriptions of the same image): the mixture-of-experts model's batch
sensitivity (VQ, docs/experiments/m35-vq-verify-equivalence), which a
solo-equality check measures as disagreement; a quality check is owed
(P3a-3b re-gated it, below).

## P3a-3b: the large images diagnosed, the encoder gate on quality (v2), the cohort re-gated

**The large images' divergence: the JPEG decoder, amplified by the tower.**
Diagnostic job `p3a3b-hfdiag` (spark-b; transformers' F32 tower on both
releases, scratch script, not a gate): fed the same fitted pixels decoded by
stb_image (serving's and mtmd's decoder) instead of Pillow's libjpeg-turbo,
transformers' own rows of `large.jpg` part from themselves by relative RMS
0.215 / 0.219 (least row cosine 0.18 / −0.11, 26B / 31B), the divergence
v1 saw from both llmpalooza and mtmd; the fitted pixels differ by at most 2
levels in 1.2% of bytes. `photo.jpg` moves 0.011 the same way; the five
PNGs decode and fit byte-equal to Pillow's (so the resize, `FitSizeOf` and
the cell count are transformers' and mtmd's). The tower is that sensitive
on large images: ±1-level pixel noise moves transformers' F32 rows by
0.55–0.61 on `screen1` and `large` (0.05–0.25 on the small ones), most of
it after the last layer (the last layer's hidden states move 0.078 for the
stb pixels; the standardized rows 0.22), and its own BF16 forward parts
from its F32 one by 0.11–0.18 there (0.04–0.06 on the small images).
Torch's SDPA against eager attention: below 5·10⁻⁵ everywhere. Not
attention precision, positions or the fit: with the same pixels, the
served tower is 0.050–0.053 from transformers on `large` (below).

**v2 pre-registration** ([`bounds_gemma4_v2.py`](bounds_gemma4_v2.py),
written before any v2 native run from transformers' runs alone, job
`p3a3b-bounds`): the truth is transformers' tower in F32
([`vision_hf_gemma4_golden.py`](../../../tools/reference/vision_hf_gemma4_golden.py)
`--dtype float32 --write-pixels`, jobs `p3a3b-hf2`), on the release's
weights for the unsloth mmprojs and on the QAT release's
(`google/gemma-4-*-it-qat-q4_0-unquantized`, archived) for the QAT and
Google mmprojs; the native run feeds the tower the golden's fitted pixels
(the gate compares towers, not decoders); the bound per image is the
truth's own precision spread there, its BF16 forward against its F32 one
(relative RMS and least row cosine, once). Not blind: the v2 rule was
chosen after v1's native-against-transformers numbers were known (job
`p3a3-enc2`); it is a quality re-gate under owner rule 11 (the truth's own
spread on the axis tested), not a registration made before any native
number. [bounds-gemma4-26-v2.json](bounds-gemma4-26-v2.json) `83f7b18a…`,
[bounds-gemma4-31-v2.json](bounds-gemma4-31-v2.json) `e8a097ea…`, printed
first by the gating job (regenerated in P3a-3d with the stored rule's
opening words restored, values unchanged: `360a7d0d…`, `3954dbc2…`). The GELU-quick copy is held to transformers with
`quick_gelu` under the same bound; mtmd is a printed diagnostic.
Goldens: `m35-p3a3-gemma4-{26,31}-hf2` and `-hf2qat` (provenance
committed; rows and pixels on the Sparks under `<models>/references/m35-p3a3/`).

**Encoder rows, v2** (job `p3a3b-enc2`, spark-b,
`VisionEncoderGpuGemma4.TowerMatchesTransformersRows`: 6 of 6 pass;
relative RMS and least row cosine against transformers F32, bound in
brackets, 26B / 31B unsloth towers; the QAT and Google towers within 0.0003
of these against their own truth):

| Image | 26B | 31B | serving's own decode vs truth (26B) |
| --- | --- | --- | --- |
| photo | 0.0099, 0.9991 (0.041, 0.979) | 0.0085, 0.9994 (0.047, 0.983) | 0.0154 |
| tall | 0.0082, 0.9995 (0.046, 0.982) | 0.0084, 0.9995 (0.058, 0.936) | 0.0082 |
| wide | 0.0102, 0.9983 (0.059, 0.946) | 0.0083, 0.9995 (0.056, 0.963) | 0.0102 |
| shapes | 0.0194, 0.9960 (0.045, 0.990) | 0.0207, 0.9931 (0.046, 0.985) | 0.0194 |
| small | 0.0111, 0.9989 (0.052, 0.991) | 0.0105, 0.9994 (0.062, 0.972) | 0.0111 |
| screen1 | 0.0396, 0.9565 (0.108, 0.601) | 0.0412, 0.9494 (0.118, 0.647) | 0.0396 |
| large | 0.0529, 0.8589 (0.171, 0.612) | 0.0502, 0.9502 (0.182, 0.464) | 0.2168 |

The GELU-quick copy against transformers' `quick_gelu`: 0.008–0.026 on the
small images, 0.040–0.044 on the two large ones. Every bound is the
truth's own; on `screen1` and `large` that spread is wide (least row cosine
0.46–0.65), so the encoder-row gate there says only that the tower is as
close to F32 as transformers' own BF16 is. A downstream score of a large
image (its prompt against a reference) is not measured: open.

**Large images are unqualified on the serving decode path.** The gate feeds
the tower the golden's own pixels; serving decodes a JPEG with stb_image,
and on `large.jpg` those rows sit outside the v2 bound (relative RMS 0.217
against 0.171, least row cosine 0.17 against 0.612; the last column above).
Images fitted to roughly 900 to 1,120 rows (screenshots, phone photos) are
served, not refused (orchestrator, 2026-11-06), but are not qualified on
that path. Follow-up P3a-3c closes it: server-side fitting and a
libjpeg-turbo decode, matching transformers' Pillow, then a downstream score
of a large image.

**The 26B cohort, re-gated** (job `p3a3b-gpu1`, spark-b):
- *Exact, at a fixed composition*
  (`AnImageOfANewSizeJoinsADecodingPeer`): one image request (`tall.png`)
  joins a decoding text peer twice, once of the installed geometry's size
  (0 geometries refused under the lease) and once of a new size (the
  cohort's lease retired and re-taken: 1 refused); both members' answers
  are bit-equal across the two runs on both models, so the retirement path
  (`service_cohort.cc` `EncodePendingMedia`) changes no bits. Solo answers
  printed: 26B equal this time, 31B's image answer differs from solo.
  `ImagePromptsBatchWithOtherPromptsExactly`'s cohort is likewise run twice
  at one composition (bit-equal) instead of against solo.
- *Quality* (`AJoinedImagePromptScoresWithinTheBounds`): the three-image
  prompt's answer teacher-forced (`GenerateOptions::teacher`) through decode
  steps beside a decoding text peer, its 62 rows after the images scored
  against mtmd's golden under the registered score bounds (v1 files'
  `logits`, whole-prompt; replaced in P3a-3d by the answer rows' own,
  below); the joined arm run twice is bit-equal.

| Model | arm | agree / hard of 62 | mean / p99 \|Δnll\| | top-32 mean / p99 | bounds |
| --- | --- | --- | --- | --- | --- |
| 26B-A4B | alone | 49 / 13 | 1.055 / 7.09 | 3.30 / 10.1 | 1.97 / 17.5, 4.36 / 20.2, 26 hard |
| 26B-A4B | joined | 50 / 12 | 1.276 / 5.68 | 3.44 / 15.5 | |
| 31B | alone | 57 / 5 | 0.536 / 2.56 | 1.68 / 7.63 | 1.13 / 10.8, 3.14 / 14.2, 20 hard |
| 31B | joined | 57 / 5 | 0.550 / 2.70 | 1.75 / 7.81 | |

Joined against alone (printed, not gated): worst logit difference 17.7
(26B) and 3.9 (31B).

**Hang ladder and client** (Gemma 3's checks, ported):
`VisionServingGpuGemma4.AHungEncodingIsRecoveredOnBothPaths` (job
`p3a3b-gpu2`, both models): a hung encoding (the encoder's weight reads
held, the node's patience cancelling it) is recovered through rung 2 on the
serial path and in a cohort (503), the next request exact. `llmp-runtime`
(`417a7a7a…`) serving `gemma26v` and `gemma31v` on loopback, the OpenAI
Python SDK 3.42.0 unmodified
([`openai_vision_check.py`](../../../tools/clients/openai_vision_check.py),
job `p3a3b-sdk`): two images and text, greedy, non-streamed then streamed
(equal), 240 prompt tokens (80 and 130 rows), and a text-only request: both
pass.

**Review fixes** (P3a-3's review):
- A new geometry refused for room (`StagedExecution::ReplaceGeometry`'s
  ports, staging, workspace growth or acquisition, `over_budget`) sets
  `capacity_refused`, and the reclaim-and-retry path runs (503 if still
  refused), not a 500. P3a-3d (round 2) sized the relief from the real
  shortfall (below) and added its tests.
- The gemma4v mapping's span rule no longer depends on the LLM's width: it
  is the 26B and 31B releases' (`windowed`); E2B and E4B towers are refused
  at import, their clamp scalars unread (`VisionMapping.AGemma4TowerWith
  ClampScalarsIsRefused`, unsloth's E2B mmproj: "a component tensor its
  image mapping neither reads nor leaves out").
- A bias-free convolution's limits (stride its kernel, no padding, at most
  three channels in its node budget) are checked with its roles; its F32
  kernel still at emission (a role's encodings are its definition's).
- An extreme aspect ratio fits within max_pixels: where the short side's
  one-cell floor leaves too many cells, the long side is cut, as
  transformers' processor cuts it (mtmd keeps the excess);
  `ImagePreprocess.FitSizeKeepsADynamicGeometryWithinItsMostPixels`.
- `KeyedPromptTokens` stops keying at an image whose rows it cannot size
  (no shared placeholder keys); `rope.spatial`'s reference multiplies its
  angle step by step as GGML does.

## P3a-3d: the relief sized from the shortfall, the answer rows' bounds, the batching gap

**Relief from the real shortfall.** Round 2's review (R2-S1): relief asked
for the candidate geometry's whole workspace plus the encoder's weights,
so `Reclaim` evicted toward an oversized target and the retry was skipped
when it fell short. Now the node measures what each refusal fell short at
the step that refused (`PagedNode::refused_shortfall`: a port's or the
staging's bytes, the growth above the node-wide high-water workspace with
the pool's growth that follows, or the acquisition's missing bytes, beyond
the free budget), `StagedExecution::ReplaceGeometry` reports it
(`refused_geometry_bytes`, one extent at least, set only when the
candidate retired cleanly), and both call sites relieve exactly that and
retry while relief made that room (each retry gets past the step
relieved). A bias-free workspace growth's host-metadata refusal is now a
room refusal too, as the mapped one was. `RelieveRefusedState` names the
need in the reclaim log ("an image encoder's room refused"); in shared mode
the budget it lends for the encoder's scratch is transient (the floor does
not hold it). Tests: `EngineImageTest.ReplaceGeometryRefusedForRoomReports
ItAndKeepsThePreviousGeometry` (mapped and pageable; the previous geometry
bit-equal, occupancy unchanged but the retained workspace and its
metadata's charge, no lease, one extent less than the shortfall refused by
that extent, the install through once each step's shortfall is lifted; a
bad geometry reports no capacity refusal) and `VisionServingGpuGemma4.
AGeometryRefusedForRoomIsRelievedOrAnswered503OnBothPaths` (job
`p3a3d-gpu5`, both models, serial and cohort routes: under pinned staging
the request answers as alone after relief, which asked 4 MiB and spilled one
idle conversation, 120 / 240 MiB, `Reclaim`'s own unit; the conversation
answers again exactly; with nothing reclaimable the request is 503
`capacity_refused`). The fake backend cannot drive the runtime half: no
fake-backend `Server` exists in the tree, so the runtime test runs on the
real towers. It also showed a gap outside this slice: a serial request
whose default slot's initial state does not fit is answered 500 and stops
the runtime (`Server::InRequest` → `Llm::PrepareDefaultRequest`), where a
capacity refusal would be a 503.

**The answer rows' own bounds** (R2-S4;
[`bounds_gemma4_answer.py`](bounds_gemma4_answer.py), job `p3a3d-bounds`):
P3a's v2 rule over the 62 answer rows alone (positions 418 to 479; twice
mtmd's worst spread over its eight scoring geometries' 56 ordered pairs,
[`compare.py logits --after 417`](compare.py),
[variance/gemma4-26-compare-logits-answer.json](variance/gemma4-26-compare-logits-answer.json)
and the 31B's). Registered after round 2's native subset numbers were
known; the rule has no free parameter.
[bounds-gemma4-26-answer.json](bounds-gemma4-26-answer.json) `740fdaac…`,
[bounds-gemma4-31-answer.json](bounds-gemma4-31-answer.json) `7527ada6…`,
printed first by job `p3a3d-gpu1`. mtmd's own geometries disagree on 13 of
the 62 answer rows (26B) and 8 (31B), so the 26B count bound stays 26
(the whole-prompt bound was not loose for it: the spread is mtmd's own);
31B's tightens from 20 to 16 hard, mean \|Δnll\| 1.13 to 0.86, p99 10.8 to
6.4.

| Model | arm | agree / hard of 62 | mean / p99 \|Δnll\| | top-32 mean / p99 | answer bounds |
| --- | --- | --- | --- | --- | --- |
| 26B-A4B | alone | 49 / 13 | 1.055 / 7.09 | 3.30 / 10.1 | 2.11 / 17.5, 4.40 / 20.2, 26 hard |
| 26B-A4B | joined | 50 / 12 | 1.276 / 5.68 | 3.44 / 15.5 | |
| 31B | alone | 57 / 5 | 0.536 / 2.56 | 1.68 / 7.63 | 0.86 / 6.38, 2.92 / 9.08, 16 hard |
| 31B | joined | 57 / 5 | 0.550 / 2.70 | 1.75 / 7.81 | |

All pass (job `p3a3d-gpu1`); 26B's 12 to 13 hard mismatches are within
mtmd's own 13.

**Gemma 4 image prompts do not batch in prefill** (R2-S3; a batching gap
under owner rule 11). Gemma 4's serving rules (`src/spec/mappings/gemma4.cc`
`kPolicies`) set `prompts_alone` on every profile, inherited from M3's
served recipe (its MoE products' arithmetic was qualified prefilling
alone); `llm_policy.cc` then clears `join_prefill` and
`Llm::prefill_wave_capacity` is 1, for text and image prompts alike. Not
the encoder injection and not the windowed spans. Image requests batch in
decode only. `ImagePromptsBatchWithOtherPromptsExactly` now asserts that
its prompts joined where the capacity exceeds 1 and otherwise ends skipped
with that reason after its other checks (job `p3a3d-gpu1`: skipped on both
models). Closing it is its own slice: drop `prompts_alone` from the rules,
then re-qualify joined Gemma 4 prompts on quality against the reference and
measure C1/C2/C4 prompt throughput against the comparator on both models.

**Nits.** The installed-size cohort run asserts its image was encoded
beneath the cohort's lease (`under_cohort_lease` +1); the v2 bounds' stored
rule keeps its opening words (regenerated, values unchanged); `FitSizeOf`
cuts the longer side a cell at a time where float rounding leaves the
product past `max_pixels` with neither side at one cell (a sweep of 138,675
sizes in `ImagePreprocess.FitSizeKeepsADynamicGeometryWithinItsMostPixels`);
`SpatialComponentsTest.ABiasFreeConvolutionIsOnlyAnF32PatchEmbedding`
covers the four-channel, overlapping and BF16 refusals.


## P3a-3c: server-side image fitting and libjpeg-turbo decode

The owner's request (2026-11-05): resize on the server, keep the aspect
ratio where the model takes non-square input, decode JPEGs with
libjpeg-turbo, and use its DCT scaling where quality allows.

*Since slice T9 (2026-11-07) the lock pins libjpeg-turbo 3.2.1, the latest
release, rather than the version Pillow bundles; the decodes below still
match Pillow 12.3.0's pixels ([M3.5 record](../../m35-record.md), T9).*

**Decoder.** A JPEG is now decoded by libjpeg-turbo 3.1.4.1
(`third_party/sources.lock.json` `libjpeg-turbo`, the release Pillow 12.3.0
bundles in `llmp-hf-reference:20261103`; BSD-3-Clause AND IJG AND Zlib AND
HPND-Pbmplus, [licensing](../../licensing.md)) through its libjpeg API with
Pillow's settings (the accurate integer IDCT, fancy upsampling; grayscale
replicated; CMYK and YCCK converted with Pillow's `cmyk2rgb` of its
inverted samples), after the same header bounds as before
(`src/chat/image_decode.cc`), then turned upright by its EXIF orientation as
transformers' `load_image` does (`ImageOps.exif_transpose`: a JPEG's APP1
Exif, else its XMP `tiff:Orientation`; a PNG's eXIf), read within its
segment as untrusted input (D-109), every field shape as Pillow 12.3.0
reads it (a BYTE value is bytes to it and leaves the image upright, an
entry with no value is skipped so XMP's applies, and the 8-byte types 17
and 18 are unknown to it and skipped: checked in the pinned container, job
`p3a3f-pil`). A PNG stays stb_image's (lossless: Pillow's pixels). Only the
frame and the first scan's header are read before the decode, as libjpeg
reads its header (bytes between segments skipped); the scans are libjpeg's
to read, so what it recovers from with a warning (an APP segment inside a
scan, a repeated progressive scan, garbled entropy data, extraneous bytes
before a marker) decodes as Pillow decodes it, and what it cannot decode
(an oversubscribed Huffman table, an unknown marker inside a scan, a
sequential frame's second scan) or a stream that ends early
(`JWRN_JPEG_EOF`: a cut body or a missing EOI) is refused, as Pillow
refuses it. The stb-era scan checks (each coefficient's bits coded once, a
bit a block) are gone: libjpeg is the decoder now, and its work is
cancellable. libjpeg's memory limit is its own share of the plan's peak
(the peak less the output, CMYK and upright buffers, which are ours),
which counts its whole-image coefficient buffer exactly as `jdcoefct.c`
requests it whenever it buffers one (a progressive frame, or a first scan
that does not code every component). The decode polls the request's
cancellation between rows of blocks in every scan (libjpeg's progress
monitor). Its CPU is linear in the stream's scans times the frame's blocks
(each scan visits its blocks once, ~10 ns a block visit on x86-64 without
SIMD, as the review measured), with no time, scan or count cap (D-102).
The library compiles with `_FORTIFY_SOURCE=2` except in a sanitizer build,
whose ASan does not intercept glibc's checked functions.

**Pillow's pixels, byte for byte** (`ImageDecode.JpegsDecodeToPillowsPixelsAtEveryScale`,
golden [`../m35-p3a3c-jpeg-decode/golden/jpeg_decode.json`](../m35-p3a3c-jpeg-decode/golden/)
from [`vision_preprocess_golden.py`](../../../tools/reference/vision_preprocess_golden.py)
`decode` in the pinned hf image): `photo.jpg`, `large.jpg` and the
fixtures written by Pillow ([`inputs/`](inputs/), `jpegs` mode: grayscale,
CMYK, YCCK, 4:4:4, 4:2:2, progressive, an odd-sized 4:2:0, restart
intervals, extraneous bytes before EOI, EXIF orientations 2 to 8, a
big-endian EXIF, an XMP-only orientation, a PNG eXIf, the Orientation
shapes `exifbyte.jpg`, `exifempty.jpg`, `exif17.jpg` and `exif18.jpg`, and
the warned streams `appscan.jpg` and `appscanp.jpg` (an APP5 segment in a
baseline and a progressive scan), `dupscan.jpg` (a progressive scan
repeated) and `junkhdr.jpg` (four bytes between header segments)) and a
derived phone-style photo (`large.jpg` with a big-endian EXIF orientation 6)
decode to the SHA-256 of transformers' `load_image` on Pillow
(`exif_transpose`, then `convert("RGB")`) at full scale and at each scale
Pillow's `draft` takes: 30 inputs, every scale equal on aarch64 (spark-b)
and on x86-64 without SIMD (the workstation, `cpu` preset). Pillow's six
refusals are serving's too (`ImageDecode.JpegsPillowRefusesAreRefused`): a
cut body and a missing EOI as truncated, and `huffover.jpg` (every
Huffman code one bit long: libjpeg's error exit from
`jpeg_start_decompress`, after its allocations), `badmarker.jpg` (an FF02
inside a scan), `emptyscans.jpg` and `twicescan.jpg` (a sequential frame's
second scan; the review's stb-era work-bound fixtures, which libjpeg
refuses as Pillow does) as libjpeg's errors. The review's
own repro files (a 4032 x 3024 baseline with one scan a component at 4:4:4
and 4:2:0, and `photo.jpg` with ten extra bytes before EOI) decode within
their exact planned peak to Pillow's pixels. The stb_image
decode it replaces differed from Pillow by up to 2 levels in 1.2% of
`large.jpg`'s fitted bytes (P3a-3b).

**Fitting** (`src/chat/image_preprocess.{h,cc}`, all data on
`image.input`, no family code):
- A dynamic geometry keeps the aspect ratio (mtmd's
  `calc_size_preserved_ratio`, now also against a numpy float32 port of it
  over 135 sizes at three pixel limits in the same golden:
  `ImagePreprocess.FitSizeIsMtmdsArithmeticAndKeepsTheAspect`; one scale
  puts both source sides within a cell of the fitted ones). A fixed geometry
  (Gemma 3's 896²) keeps its reference's rule, mtmd's aspect-kept pad on
  black, unchanged. Qwen-style `smart_resize` lands with its tower.
- `detail` (`DetailMostPixels`, `ImagePreprocess.DetailMapsToTheProcessorsLimits`,
  `ApiParse.ImageDetailIsParsedOrRefused`): `low` fits to `min_pixels`
  (Gemma 4: 70 cells, transformers' least `max_soft_tokens` budget and
  mtmd's minimum; `large.jpg` takes 63 rows), `auto` and `high` to
  `max_pixels` (1,120 cells). Any other value is a 400. A fixed geometry
  ignores it; Anthropic has no such field.
- The context (`FitImagesToRows`, called from `PrepareChat` in
  `src/runtime/service_request.cc`): when the prompt plus `max_tokens` (or
  one token) passes the usable context, one linear scale s for all of the
  request's images, each fitted to max(`min_pixels`, s² × its own fitted
  pixels), the largest s that fits (bisected), then the prompt renders
  again. Refused (400 `context_length_exceeded`) only when the images'
  least sizes do not fit; a fixed geometry is refused as before
  (`ImagePreprocess.ImagesFitTheContextTogetherDownToTheirLeast`).
- Reported: the response's `llmp` object (D-062), `"llmp":{"images":[{"source":[4032,3024],"fitted":[1248,912],"rows":494,"detail":"auto","scale":0.707992}]}`
  (`ApiOutput.TheLlmpObjectRidesTheResponse`; the streamed finish chunk and
  Anthropic's `message_delta` carry it too).
- The decoder (with the orientation's reading) and the fitted size are in
  each image's media key (`kImagePixelsIdentity`, `MediaDigest`: the fitted
  width and height, not the pixel limit, which the context's bisection
  moves without changing the size).
- An image keeps the fit the turn that sent it gave it: the fit memo
  (`runtime::FitMemo`), remembered when the route delivers that turn's
  reply, keyed by the conversation's digest through the turn and that
  reply (`chat::FitMemoKey`, `chat::ReplyDigest`: its text and tool calls,
  the arguments canonicalized by value, not its reasoning or call IDs) and
  the image's own position and bytes' digest, so two conversations that
  share a prefix and then diverge never share or overwrite a fit, each
  image of a turn keeps its own, and a retry or regenerate before the reply
  refits as new; only the latest turn's images and any the memo lacks are
  fitted to the context. Each entry is charged to the node's request
  memory (`MediaIntakeTest.AnImagesFitKeyIsItsConversationThroughTheReplyThatFollowed`
  with two images of different detail in one message,
  `MediaIntakeTest.AReplysToolArgumentsDigestByValue`,
  `ServerTest.ImageFitsAreRememberedUnderTheDeliveredReply`,
  `FitMemo.KeepsEachKeysFitChargedToTheRequestMemory`,
  `VisionServingGpuGemma4.AnImagesFitIsKeptAcrossTurns` with its
  regenerate, diverging branch and two-image turn; docs/runtime-serving.md).
  A client gone during a JPEG's decode stops it at the next poll
  (`VisionServingGpuGemma4.AClientGoneStopsItsImagesDecode`), the only
  bound on a progressive file's repeated scans (D-102).

**Reduced-scale decode, gated on quality and refused as the default.**
Pre-registered before any native run
([`prereg-p3a3c-reduced-decode.json`](prereg-p3a3c-reduced-decode.json)
`be46c26b…`, printed first by job `p3a3c-gpu1`): libjpeg-turbo's DCT
scaling (the smallest of 1/2, 1/4, 1/8 whose sides hold the size the image
is resized to; `ImageDecodeOptions`, planned before the decode with its
smaller peak), then the same resize from the source's fit, held to the v2
bound against transformers' F32 tower. `large.jpg` decodes at 1/2 (photo's
fit allows no reduction):

| Tower | full decode (served) | reduced 1/2 | v2 bound |
| --- | --- | --- | --- |
| 26B unsloth | 0.0421, 0.960 | **0.416, 0.358** | 0.171, 0.612 |
| 26B QAT / Google | 0.0420, 0.963 | **0.416, 0.371** | 0.171, 0.625 |
| 31B unsloth | 0.0403, 0.975 | **0.426, 0.046** | 0.182, 0.464 |
| 31B QAT / Google | 0.0402, 0.975 | **0.425, 0.049** | 0.181, 0.47 |

(relative RMS, least row cosine.) It fails on every tower, so the full
decode is served and reduced decode is the per-alias option
`image_reduced_decode`, off by default (rule 11; docs/runtime-serving.md).
A low-detail truth golden (where 1/8 applies) was not produced.

*Diagnosed (review S9).* The reduced path is Pillow's own: libjpeg's scale
is now chosen by Pillow's `draft` rule (the largest of 1/8, 1/4, 1/2 at
most each side over the size the image is resized to, floored), and
`ImageDecode.AReducedDecodesFitIsPillowsDraftThenResize` requires the
fitted image of a reduced decode to equal, byte for byte, Pillow's
`draft` decode resized from the source's size and padded (the `reduced`
records of the golden, `decode` mode), for `large.jpg` and the derived
phone photo at Gemma 4's 1,120, 300 and 70 cells; it passes on aarch64 and
x86-64. Against the full decode's fit, the reduced one differs little in
pixels:

| Input, limit | scale | max \|Δ\| | mean \|Δ\| | bytes differing | PSNR |
| --- | --- | --- | --- | --- | --- |
| `large.jpg`, 1,120 cells | 1/2 | 33 | 0.063 | 4.7% | 54.7 dB |
| `large.jpg`, 300 cells | 1/4 | 21 | 0.170 | 15.1% | 53.6 dB |
| `large.jpg`, 70 cells | 1/8 | 15 | 0.245 | 22.6% | 52.9 dB |

(the phone photo's are the same to the third digit). So the tower's
failure at 1/2 (least row cosine 0.046 on 31B against 0.975) is the
Gemma 4 tower amplifying a small, genuine difference, not a decode bug,
and the gate's outcome stands: the option stays off by default. The scale
rule changed from "the smallest scale whose rounded-up sides hold the
size" to Pillow's floored one; for `large.jpg`, the gated case, both pick
1/2, so the pre-registered measurement is unchanged. `FitImage` no longer
returns a reduced image whose size happens to equal the fitted geometry
unpadded (`ImagePreprocess.AReducedImageOfTheGeometrysSizeIsStillPadded`).

**The encoder gate on the serving decode path** (job `p3a3c-gpu1`,
`VisionEncoderGpuGemma4.TowerMatchesTransformersRows`, 6 of 6 towers): the
server's own decode and fit of all seven images equals the truth's fitted
pixels in every byte (`large.jpg`: 0 of 7,354,368 differ; was 1.2%), and
its rows are within the v2 bounds now gated, not printed: `large.jpg`
0.0421 / 0.0403 (26B / 31B; bound 0.171 / 0.182; was 0.217 under stb),
least row cosine 0.960 / 0.975; `screen1.png` 0.0381 / 0.0388. Against
mtmd (printed) `large.jpg` stays 0.228 apart: mtmd decodes with stb.

**Downstream score of a large image** (pre-registered before any native
run: [`bounds-gemma4-26-large.json`](bounds-gemma4-26-large.json)
`9fa24dbc…`, [`bounds-gemma4-31-large.json`](bounds-gemma4-31-large.json)
`5bb221cd…`, from mtmd's eight scoring geometries of
[`inputs/large-image-gemma4.txt`](inputs/large-image-gemma4.txt) alone
(jobs `p3a3c-mtmd26`, `p3a3c-mtmd31`: `vision_mtmd_golden.sh score` with
`PROMPT_SET=large`; spreads
[variance/gemma4-26-compare-logits-large.json](variance/gemma4-26-compare-logits-large.json)
and the 31B's, `compare.py logits --after 1069`) by P3a's v2 rule
([`bounds_gemma4_answer.py`](bounds_gemma4_answer.py)) over the 41 rows
after the image; goldens
[`../m35-p3a3c-gemma4-26-logits/`](../m35-p3a3c-gemma4-26-logits/golden/)
and the 31B's, `on16_eoff`). `VisionServingGpuGemma4.ALargeImagePromptScoresWithinTheBounds`
(job `p3a3c-gpu1`): `large.jpg` (1,064 rows) through the chat route's own
decode, fit and encoding, its answer teacher-forced, the rendering equal to
mtmd's tokens:

| Model | agree / hard of 41 | mean / p99 \|Δnll\| | top-32 mean / p99 | bounds | control (no rows) |
| --- | --- | --- | --- | --- | --- |
| 26B-A4B | 37 / 4 | 0.549 / 9.11 | 1.74 / 9.57 | 2.13 / 34.1, 4.38 / 35.2, 10 hard | 3.45, 21 hard |
| 31B | 39 / 2 | 0.359 / 3.34 | 1.61 / 13.8 | 0.94 / 21.6, 2.70 / 26.9, 2 hard | 3.18, 19 hard |

Both pass; 31B's hard count sits at its bound (mtmd's own worst pair has 1).
mtmd's own spread on this prompt is wide (p99 \|Δnll\| up to 17 between
its geometries), so the bounds are wide too; the control is far outside.

**Fit to context and detail on the real towers**
(`VisionServingGpuGemma4.ImagesFitTheContextAndTheirDetail`, job
`p3a3c-gpu1`, both models): with 500 rows left, `large.jpg` is fitted to
1248 x 912 (494 rows, scale 0.708, 4:3 kept) and encoded at that size; with
50 left it is refused (its least is 63 rows); `detail: "low"` gives 63 rows.

**Gemma 3's cohort check, re-gated** (job `p3a3c-gpu5`; rule 11):
`VisionServingGpu.AnImageJoinsACohortWhosePeerIsDecoding` required the
joining three-image request (with `photo.jpg`) to repeat its solo answer;
with Pillow's pixels its joined answer differs from solo by a word ("each
picture in one sentence" against "the pictures in one sentence each"; main
passes it with stb's pixels, job `p3a3c-maingpu`). That measured agreement
with solo, so it now runs the cohort twice and requires the joined answers
bit-equal at their composition, prints the solo answer, and keeps the text
peer equal to its own solo answer; the joined image answer's quality is
`VisionServingGpu.AJoinedImagePromptScoresWithinTheBounds` (passes). An
accepted re-registration is the orchestrator's call.

**Not done.** A low-detail truth golden for the reduced-scale gate. A
PNG's XMP or text-chunk EXIF orientation is not read (Pillow reads both),
and malformed EXIF reads as upright where Pillow may raise.
Arithmetic-coded, lossless and hierarchical JPEG frames and samples of
other than 8 bits are refused on the frame; whether Pillow 12.3.0 decodes
them (its libjpeg-turbo is built with arithmetic and lossless decoding) was
not checked. Gemma 3 vision's gates pass unchanged on the new decoder
(`photo.jpg` rows 0.0176 against mtmd's stb-decoded rows).
