<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 P4: audio input (Gemma 4 E4B's conformer), first part

Slice P4 brings audio input up with Gemma 4 E4B as the audio carrier. This
first part (orchestrator's split, 2026-11-06) covers:

- the audio tower as an encoder stage of shared components, imported from
  the archived GGUF mmproj, with its clipped linears' bounds read as
  parameters;
- the host front end: WAV decoding, the resampler, the 30 s windows and the
  log-mel features;
- the reference generators and the pre-registered gates, and the gates'
  native runs.

P4a ran before E4B's text decoder existed (slice F16e). The teacher-forced
score gate, transcription with its WER, chat `input_audio`,
`/v1/audio/transcriptions`, the `llmp.audio` report and batching beside text
requests are **P4b**, below. See "Not done" for what remains.

## Inputs and pins

| Item | Identity |
| --- | --- |
| Tower | `unsloth/gemma-4-E4B-it-GGUF@bfc15c382204943c3a8fff0c750b94ae2364d7a3`, `mmproj-BF16.gguf`, from the archive. It is imported here with `llmp import … --component audio` by the `clip_audio` mapping, giving artifact `7b534e8f…` (P4b, with its `transcribe` and `wrap` data: `3535dccb…`) |
| Truth | `google/gemma-4-E4B-it@ee0ef6023621cff504d758262d4e04895a5af4a2` (`model.audio_tower.*`, `model.embed_audio.*`; `processor_config.json`'s feature extractor) |
| Clips | [`inputs/`](inputs/): 23 synthetic WAV clips and 2 transcript JSON files (complete inventory and origin below), all synthesized from original texts by Kokoro-82M (`hexgrad/Kokoro-82M@f3ff3571…`, Apache-2.0) |
| Generator | [`tools/reference/audio_gemma4_golden.sh`](../../../tools/reference/audio_gemma4_golden.sh) and [`.py`](../../../tools/reference/audio_gemma4_golden.py) (`clips`, `resample`, `resample16`, `hf-encode`, `hf-encode-resampled`, `mtmd-encode`, `pack-*`), offline in `llmp-tts-reference:20261103`, `llmp-hf-reference:20261103` (transformers 5.22.1) and `llmp-llamacpp-reference:20261103` (llama.cpp `d8123504`, b11429) |

### Input media provenance (`inputs/`, 25 files)

Every audio clip under [`inputs/`](inputs/) (including [`inputs/spread/`](inputs/spread/)) is synthetically spoken by Kokoro-82M (`hexgrad/Kokoro-82M@f3ff3571…`, Apache-2.0) from original English sentences authored by llmpalooza contributors; no human recordings or third-party audio corpora are used. Each file carries a `.license` sidecar (`SPDX-FileCopyrightText: 2026 llmpalooza contributors`, `SPDX-License-Identifier: Apache-2.0`).

| Files | Origin & generation method | License |
| --- | --- | --- |
| `lights.24k.wav`, `library.24k.wav` | 24 kHz 16-bit PCM originals synthesized by Kokoro-82M (voice `af_heart`) from original texts in `transcripts.json` via [`audio_gemma4_golden.py`](../../../tools/reference/audio_gemma4_golden.py) `clips` in `llmp-tts-reference:20261103` | Apache-2.0 (llmpalooza contributors; Kokoro-82M Apache-2.0) |
| `lights.wav`, `library.wav`, `forecast.wav`, `garden.wav` | 16 kHz 16-bit PCM clips (`lights` 3.8 s, `library` 9.2 s, `forecast` 14.7 s, `garden` 26.3 s) synthesized at 24 kHz by Kokoro-82M (voice `af_heart`) and resampled to 16 kHz with `soxr` VHQ via `audio_gemma4_golden.py` | Apache-2.0 (llmpalooza contributors; Kokoro-82M Apache-2.0) |
| `lights.44k.wav`, `lights.48k.wav`, `library.44k.wav`, `library.48k.wav` | 44.1 kHz and 48 kHz 16-bit PCM fixtures resampled from the 24 kHz Kokoro originals with `soxr` VHQ for P4b's multi-rate resampler gates (`audio_gemma4_golden.py`) | Apache-2.0 (llmpalooza contributors; Kokoro-82M Apache-2.0) |
| `garden+forecast.wav` | 16 kHz 16-bit PCM two-window fixture (41.5 s: `garden.wav` + 0.5 s silence + `forecast.wav`), committed in P4b for multi-window audio tests | Apache-2.0 (llmpalooza contributors; Kokoro-82M Apache-2.0) |
| `spread/sp01.wav`–`spread/sp12.wav` | Twelve 16 kHz 16-bit PCM clips (4–13 s) synthesized by Kokoro-82M across twelve voices (`af_bella`, etc.) from original texts in `spread/transcripts.json` via `audio_gemma4_golden.py` (slice AUDIO-G) | Apache-2.0 (llmpalooza contributors; Kokoro-82M Apache-2.0) |
| `transcripts.json`, `spread/transcripts.json` | Original ground-truth transcript metadata authored by llmpalooza contributors | Apache-2.0 (llmpalooza contributors) |

## References (before any native run)

- **Truth: transformers.** `Gemma4AudioFeatureExtractor` runs on each 30 s
  window of a clip (480,000 samples, the extractor's `max_length`, one call
  each). HF's processor itself **truncates** at 30 s (`max_length=480000,
  truncation=True`); splitting into windows is llmpalooza's choice (D-102),
  a deliberate divergence from the processor, and a later window's truth is
  HF on that window alone. `Gemma4AudioModel` and the audio `Gemma4MultimodalEmbedder` then
  run on the release's weights in F32 on CUDA; the BF16 run is the truth's
  own precision spread, and a CPU F32 run is printed beside. Golden:
  [`../m35-p4-audio-hf/golden/`](../m35-p4-audio-hf/golden/) (provenance
  only; `audio_hf.safetensors`, 58.7 MB, is kept on the Sparks under
  `~/.local/share/llmp/references/m35-p4/`).
- **Second reference: llama.cpp mtmd.** The pinned build supports Gemma 4
  audio (`tools/mtmd/models/gemma4a.cpp`).
  [`llamacpp_mtmd_vision.cc`](../../../tools/reference/llamacpp_mtmd_vision.cc)
  now encodes audio chunks too. Its rows agree with each other across
  encoder flash attention on/off and the GPU or CPU. Against the truth they
  sit at relative RMS 0.053 to 0.092, least row cosine 0.60 to 0.97. That
  is well outside the truth's own BF16 spread (0.008 to 0.033). mtmd has its
  own log-mel front end, the suspected cause, not diagnosed here (logged in
  [docs/upstream/ggml.md](../../upstream/ggml.md), "mtmd: gemma4a's audio rows
  diverge from transformers'"). mtmd is printed beside
  the gates and does not gate. Golden:
  [`../m35-p4-audio-mtmd/golden/`](../m35-p4-audio-mtmd/golden/).
- **Resampler references.** soxr 0.5 (`quality="VHQ"`) and scipy's
  `resample_poly` resample the two 24 kHz clips and four synthetic signals
  (8, 22.05, 44.1 and 48 kHz). Golden:
  [`../m35-p4-audio-resample/golden/`](../m35-p4-audio-resample/golden/).

## Bounds

[`bounds-p4.json`](bounds-p4.json) was written by
[`bounds_audio.py`](bounds_audio.py) from the references alone, before the
first native run (SHA-256 `f556d767…`). Every native job prints the hash
first.

- **Encoder, per window.** The truth's BF16-vs-F32 spread, applied once:

  | Window | rel RMS bound | least row cosine bound |
  | --- | --- | --- |
  | lights#0 | 0.0079 | 0.9998 |
  | library#0 | 0.0331 | 0.9401 |
  | forecast#0 | 0.0171 | 0.9781 |
  | garden#0 | 0.0313 | 0.8019 |
  | garden+forecast#0 | 0.0306 | 0.8019 |
  | garden+forecast#1 | 0.0094 | 0.9987 |

- **Features.** The same frames, every value within 1e-4. This is a
  judgment bound: both sides compute in F64, and an F32 ulp at these
  magnitudes is under 5e-7.
- **Resampler.** Relative RMS against soxr within soxr's own distance to
  `resample_poly` on that source (0.0063 to 0.093), with soxr's sample
  count.
- **Resampled path, v2 (provisional).** [`bounds-p4-resampled-v2.json`](bounds-p4-resampled-v2.json),
  by [`bounds_resampled_v2.py`](bounds_resampled_v2.py), written before its
  native run (SHA-256 `80e49538…`). See "The resampled path" below.

## Native runs

Every native run is on `spark` (GB10, `sm_121`), in the worktree
`m35/p4`.

**Features** (`AudioReference.LogMelFeaturesMatchTransformersExtractor`):
every window has the truth's frame count (379, 917, 1467, 2632, 2999 and
1149 frames). The largest difference is 4.77e-7, against a bound of 1e-4.

**Resampler** (`AudioReference.ResamplerWithinSoxrsDistanceToResamplePoly`):

| Source | first filter (`p4-gpu1`) | adopted filter (`p4-gpu3`) | bound (soxr vs resample_poly) |
| --- | --- | --- | --- |
| lights.24k | 0.0070 | 0.0025 | 0.0275 |
| library.24k | 0.0085 | 0.0029 | 0.0337 |
| sweep8k | 0.00076 | 0.00025 | 0.0063 |
| sweep22k | 0.0195 | 0.0062 | 0.0711 |
| tones44k | 0.0806 | 0.0155 | 0.0931 |
| sweep48k | 0.0189 | 0.0063 | 0.0609 |

Each cell is the relative RMS against soxr VHQ. Every source gives
soxr's sample count. The first filter passed too; the adopted one is
the resampled path's (below). Arithmetic checks are in `audio_test`:
a 1 kHz tone is exact to 2e-6 RMS from 8, 22.05, 24, 44.1, 48 and
44.056 kHz, a tone above 8 kHz is gone below 1e-5, and DC is kept.

**Encoder** (`AudioEncoderGpu.TowerMatchesTransformersWithinItsPrecisionSpread`;
jobs `p4-gpu2` and `p4-gpu3`, the same numbers). The tower is fed the golden's own features. The host
path uses our WAV decode and our features of the same 16 kHz clip. The
windows are four clips plus their concatenation (garden, silence, forecast).

| Window | rows | tower vs truth (rel RMS / least cosine) | host path | bound |
| --- | --- | --- | --- | --- |
| lights#0 | 95 | 0.0019 / 1.0000 | 0.0019 / 1.0000 | 0.0079 / 0.9998 |
| library#0 | 230 | 0.0023 / 0.9999 | 0.0028 / 0.9997 | 0.0331 / 0.9401 |
| forecast#0 | 367 | 0.0021 / 0.9999 | 0.0023 / 0.9999 | 0.0171 / 0.9781 |
| garden#0 | 658 | 0.0053 / 0.9958 | 0.0040 / 0.9984 | 0.0313 / 0.8019 |
| garden+forecast#0 | 750 | 0.0051 / 0.9958 | 0.0039 / 0.9984 | 0.0306 / 0.8019 |
| garden+forecast#1 | 288 | 0.0020 / 1.0000 | 0.0020 / 1.0000 | 0.0094 / 0.9987 |

Every window is well within its bound. Beside: ours against mtmd is 0.053
to 0.092, the same as the truth against mtmd.

**Exact invariants** (both in `p4-gpu2` and `p4-gpu3`):

- Every window's second run is byte-identical to its first.
- In `AWindowDoesNotDependOnItsBatchPeer`, a window's rows are
  byte-identical beside two different peers of its geometry (the clip
  reversed in time, and silence).

## The resampled path

**v1 failed.** v1 held the tower's rows from our resampled 24 kHz clips to
the encoder's precision bound (job `p4-gpu2`):

- lights: 0.166 / cosine 0.62, against 0.0079 / 0.9998;
- library: 0.073 / 0.886, against 0.033 / 0.940.

**Why.** The diagnosis comes from the reference image's numpy reproduction
of our filter. The tower is very sensitive to the top mel bins (7.6 to
8 kHz), where speech is quiet and the log magnifies small differences. In
that band our first filter (48 zero crossings, cutoff 0.96 of Nyquist)
rolled off slowly: -12 dB at 7.8 kHz and -25 dB at 8 kHz. soxr VHQ is
-30 dB at 7.8 kHz and -89 dB at 7.95 kHz. Even soxr's own 16-bit
quantization moves the rows by 0.021 to 0.064.

**v1 measured agreement, not quality.** It compared against one resampler,
on an axis the precision spread does not exercise. v2 is a re-gate, and it
is **provisional**:

- the bound is the worse, per clip, of transformers' rows of the 24 kHz
  clip resampled by soxr VHQ and by soxr HQ (librosa's default), both in
  F32, against the truth rows (transformers on the committed **16-bit**
  soxr VHQ clip);
- for both clips the VHQ term is the larger (0.0213 > 0.0195;
  0.0645 > 0.0464), so the bound is dominated by **soxr VHQ's own 16-bit
  quantization**, not by the difference between resampler qualities;
- bound: lights 0.0213 / 0.9932; library 0.0645 / 0.8272;
- `resample_poly`, a correct resampler, is printed beside: 0.188 and
  0.112. Tower-row distance on this axis measures agreement with soxr more
  than quality.

**The adopted filter.** It was chosen from the reference image's
reproduction against soxr, before the v2 native run but **after the v2
bound was written**: 13 filter settings (256/320/192/160/128 zero crossings,
β 12–14, cutoff 0.955–0.96) were swept after the bound, on the gate's own two
clips, by waveform and feature distance to soxr VHQ (12 more before it).
The adopted one: 128 zero crossings,
Kaiser β 14, cutoff 0.958 of the lower rate's Nyquist. That is soxr's
-3 dB point at 7.6 kHz, with a matching transition. Its waveform distance
to soxr drops to 0.0025 (lights) and 0.0029 (library), and its largest
feature difference to 0.20 / 0.24 (the first filter's: 1.98 / 2.32).

**v2 native run** (job `p4-gpu3`, the adopted filter):

| Clip | ours: rel RMS / least cosine | v2 bound |
| --- | --- | --- |
| lights.24k | 0.0203 / 0.9938 | 0.0213 / 0.9932 |
| library.24k | 0.0632 / 0.8308 | 0.0645 / 0.8272 |

Both pass, narrowly (5% and 2% margins, no held-out clip). Given the
selection above, this pass is provisional. The deciding gate for resampled
input is P4b's: the teacher-forced score and WER on resampled 24, 44.1 and
48 kHz input against transformers on the same input. The first filter's
rows (0.166, 0.073) would have failed v2 too.
The adopted filter costs about 1,200 multiply-adds an output sample from
48 kHz (~0.6 G for a 30 s window). An FFT resampler is a later speed-up
if a profile asks for one.

Job `p4-gpu3` ran 19 of 19 tests passing: AudioBlocks 9, Audio 6,
AudioReference 2 and AudioEncoderGpu 2.

Checks on the tree rebased onto `c207070d` (all on `spark`):

| Job | Scope | Result |
| --- | --- | --- |
| `p4-gpu4` | `-R "Audio\|Gemma4\|gemma4\|Vision\|vision" -L "gpu\|models"` | 68 of 68 passed, none skipped |
| `p4-cpu5` | spatial components, audio and vision blocks, mappings and recipes (`-LE gpu\|models\|timing`) | 119 of 119 passed |
| `p4-shared` | `-L gpu -LE "models\|timing"` | 562 of 563 |
| `p4-catalog3` | the catalog's coverage (the new components' CPU and GPU cases), audio blocks and the encoder gate | 148 of 148 passed |

In `p4-shared` the one failure was `ComponentsCatalogGpuTest`: the new
components had no catalog cases. They were added in
`tests/unit/component_catalog_cases.h` and pass in `p4-catalog3`. The
whole shared set was not re-run after that fix.

Two shared tests' accounting pins were updated for the new budgets:
`ExpandedSpatialFragmentsFitTheirBuildSpatialStepNodeBounds` and
`FullFlowPays563…` (the projection's two clamp nodes). One was rewritten
for the widened contract: `ABiasFreeConvolutionIsOnlyAnF32PatchEmbedding`
(a bias-free convolution now takes any geometry whose kernel rows fit the
node budget).

## Design

- Components (`components/audio_blocks.cc`): `audio.input`,
  `fold.channels`, `glu.halves`, `conv.depthwise`, `attention.relative`.
- Additions to shared ones:
  - `conv.spatial`: a bias-free convolution at any stride and padding, as
    one product a kernel row;
  - `norm.layer`: without a bias;
  - `projection.spatial`: input and output clamps;
  - `activation.elementwise`: relu.
- Mapping: `spec/mappings/audio_conformer.cc` (`clip_audio`, source
  architecture `clip`, `--component audio`).
- Importer: a recipe parameter may be a one-element source tensor's value
  (`RecipeParam::tensor_value`), read at import and consumed.
- Host: `chat/audio.h`. Runtime: `runtime/audio_input.h`, and the typed
  pipeline's first geometry for an audio input.
- Details: [engine-components.md, "Audio encoders"](../../engine-components.md#audio-encoders).

## P4b: the E4B decoder with its audio tower

Slice P4b runs Gemma 4 E4B (its decoder, slice F16e) with its audio tower
as one model. It is served, with one accepted exception: its pre-registered
gates ran on main with X3's fix, and one teacher-forced score case of
resampled input fails its bound ("Gate runs").

**Design.** The model is D-129's `VisionLlm` with an audio contract
(`VisionContract::audio`, from the stage's `audio.input`).

- **Building it.** `component_build_vision.cc` builds the audio encoder's
  first geometry: one whole window's features, `[128, 2999, 1]`, at most 750
  rows. Each window of another length installs its own geometry, as a
  dynamic image does.
- **Planning a clip.** `PlanAudio` (`engine_vision.h`) plans a clip from its
  header alone: the 16 kHz samples, the 30 s windows and each window's rows
  and media digest. `FitAudio` then decodes, resamples and computes each
  window's features. `KeyedPromptTokens` keys each window's rows by its
  digest, so a later turn reuses them.
- **Rendering.** `chat::Conversation::MediaRender` gains `audio`, `spans`
  and `wrap_clip`: one marker per clip, each window's rows a span, each
  window in its own `<|audio>`…`<audio|>` or the clip's in one (llama.cpp
  mtmd's), as the encoder's `audio.input` `wrap` states (`ExpandMedia`;
  review S2, chosen by the 41.5 s clip's WER, `bounds-p4b2.json`).
  `ServingOptions::diagnostic_audio_wrap_clip` runs the other for the A/B.
- **Chat requests.** `PrepareChat`'s audio branch validates clips, charges
  the decode's peak and the intake's copy of each clip's bytes, and refuses
  image and video parts; no fixed byte or duration cap applies (D-102). Its
  `llmp.audio` report is the response's `llmp` member, carried where
  `llmp.images` is.
- **`/v1/audio/transcriptions`.** The parser makes the request one chat
  turn (`api::TranscriptionChat`: the client's prompt, if any, then the
  clip, its bytes shared with the request), which runs in the cohort like
  any chat request (`Route::kAudioTranscription` is cooperative; the serial
  `NodeBackend::TranscribeAudio` remains for a backend without a cohort).
  `PrepareChat` adds the model's own instruction, its encoder's
  `audio.input` `transcribe` (Gemma 4's: its model card's ASR prompt,
  before the clip, `transcribe_before`); a model that states none refuses.
  `Stream::End` formats the transcript (`api::TranscriptText`) in the
  request's `response_format`; the JSON formats carry `llmp.audio`.
  `stream` and `timestamp_granularities` are refused; `verbose_json`'s
  `language` is the one sent, else `null`. `/v1/models` lists the model's
  input modalities (`text`, `audio`) and `llmp.transcription`; it does not
  claim `vision`.
- **Per-layer inputs of injected rows.** E4B's per-layer inputs
  (`side.per_layer`, F16e) read each row's table row by token and a
  projection of its stream. An injected encoder row reads the media token's
  table row (parameter `media_token`, which the Gemma 4 mapping states as
  the constant 0, Gemma 4's pad id in every archived checkpoint: HF's
  `Gemma4Model` swaps multimodal IDs for `pad_token_id` before this lookup.
  Reading it from the checkpoint is a follow-up: the importer keeps
  tokenizer keys auxiliary)
  and its own injected stream. `ComponentDef::side_media_rows` marks such a
  side input. `BuildStep` admits injection beside it (other side inputs
  that read tokens are still refused), and the runner's `HistoryTakesMedia`
  lets `VisionLlm` serve a target whose side rows read the history.
  `StepTransaction::DeriveSideRows` matches a media key in the history to
  its placeholder token (any step token there; tightening it to the
  renderer's placeholder is a follow-up, review N2). Tested in
  `ComponentsTest.PerLayerSideRowsReadTheMediaTokenForInjectedRows`.
- **Admission.** The tower's encoder admission is
  `gemma-4-e4b-it-audio-bf16` (`approvals.cc`: 272 tensors, inventory
  `2da5ebf5…`, spec `c68c3673…` since the review's `transcribe` and `wrap` data; first `ce8ee6ec…`). Its gate is P4a's encoder gate.

**Functional and exact tests** (`audio_serving_gpu_test`: the Q8_0 decoder
and the tower, imported in the suite):

- one model with its encoder;
- a clip renders one span per window, with the rows and the report checked
  (lights: 95 rows; the 41.5 s clip: 750 and 288; the 24 kHz original
  resampled, reported `from 24000`);
- images and FLAC are refused with 400;
- the serial chat route and the transcription route answer;
- batched beside a text prompt, from cleared branches with no shared-prefix
  checkpoint, the audio prompt's answer is byte-identical on a repeat and
  beside another text prompt of the same token length (no cross-request
  leak at a fixed composition). The run between re-sends the audio prompt
  unchanged (a regenerate): it restores its own turn checkpoint (243 of its
  246 tokens) and prefills the 3-row tail joined with the peer, whose
  1-token `<bos>` shared prefix is the one shared-prefix reuse. It is
  printed, not gated here; its quality is `bounds-p4b2.json`'s regenerate
  case. Each prompt logs which reuse it took (`Llm::Branch::last_reuse_`:
  live history, turn checkpoint, shared prefix, peer pages or nothing).

**Open finding (review B1): a truncated answer that follows the step
composition.** Before X3's fix, library's transcript sometimes starts at
its second sentence ("Visitors can borrow …"). The first report blamed a
restored shared prefix; the reuse logs showed that the restored state was the
audio prompt's own turn checkpoint (the `<bos>` shared prefix was the
peer's). The discriminating runs (`p4b-b1-gpu`, spark-b, worktree base
`e20f7968`; `AudioServingGpu.TheRestoreIsDiagnosed`, printed) put it in
neither the restore nor prefix matching:

| Run | Reuse | Answer |
| --- | --- | --- |
| serial (`SerialChat`), alone, fresh | nothing | truncated |
| serial, alone, regenerated | turn checkpoint, 243 of 246 | truncated |
| cohort of one, fresh | nothing | truncated |
| cohort of one, regenerated | turn checkpoint, 243 of 246 | whole |
| beside a text peer, fresh | nothing | whole |
| beside a text peer, regenerated | turn checkpoint (peer: `<bos>`) | truncated in one run, whole in another |
| a 203-token text prompt beside a peer, fresh, then regenerated | turn checkpoint, 200 of 203 | whole both times |

The same 246-token prompt gives either answer with nothing reused,
depending on how its prefill's steps are composed, and a text prompt does
not part on a joined restore. That fits X3's KV-shared launch-ordering race
(review candidate (a)). The arm with X3's patch 0017 overlaid against the
unpatched arm (fresh alone against fresh joined, for the audio prompt and a
text prompt of about 250 tokens) decides it.

**X3 discriminator: it was X3's race** (`p4b-d-buildA`, `p4b-d-buildB`,
`p4b-d-gpu`, spark-b; both arms the B1 code at `e20f7968`, arm B with X3's
`0017-llmp-pdl-ordered-copies.patch` overlaid as a diagnostic in a separate
source copy, never in this worktree; the text prompt 257 tokens):

| Case | Unpatched | With 0017 |
| --- | --- | --- |
| serial, fresh then regenerated | whole, then truncated | whole, whole |
| cohort of one, fresh then regenerated | whole, then truncated | whole, whole |
| beside a peer, fresh then regenerated | whole, whole | whole, whole |
| fresh alone against fresh joined, audio | truncated against whole | whole, equal |
| fresh alone against fresh joined, text | equal | equal |
| joined regenerate, text | equal | equal |

Unpatched, the audio answer moves between runs and compositions (the
cohort-of-one regenerate was whole in `p4b-b1-gpu`, truncated here), as a
race's would; with 0017 every audio case is whole and equal, and the text
prompt never parts. The truncation is X3's KV-shared launch-ordering race,
not P4b's restore, chunking or injected-row prefill. The gates run on main
once 0017 lands.

Chat rendering is unit-tested in
`StructuredContent.AudioClipsRenderOneSpanAWindow`.

**P4b checks** (all on spark-b, before X3's fix):

| Set | Job | Result |
| --- | --- | --- |
| Build, clang-format on the changed C++ files, and the touched CPU tests (`-R 'Components\|PleRows\|StepTransaction\|StructuredContent\|unit.Audio\.\|AudioBlocks\|ChatTemplate\|Transcription\|MediaIntake\|ApiChat\|Approval\|Gemma4SmallModels\|ModelSettings\|Mapping\|ImportNormalize\|Vision' -LE 'gpu\|timing'`, `--shared`) | `p4b-build7` | 552 of 552, format clean |
| `-V -R 'AudioServingGpu\|AudioEncoderGpu\|VisionServingGpu\.\|GemmaNativeV1\|ComponentsCatalogGpu\|PleRows\|ApprovalsModels' -L 'gpu\|models'` | `p4b-gpu5`, then `p4b-gpu6` | 38 of 39, none skipped; the batching test's first-run clear needed a resident model, and after the fix it passes (`p4b-gpu6`) |

The audio tower is published to the v1 store on both Sparks (`3535dccb…`; first `7b534e8f…`, replaced,
`gemma4-e4b-audio` in `tests/unit/data/v1_frozen/v1-ids.json`), as
`ApprovalsModels` requires of every encoder approval.

**Quality gates, pre-registered** ([`bounds-p4b.json`](bounds-p4b.json),
by [`bounds_p4b.py`](bounds_p4b.py) from transformers' own runs before any
native run, SHA-256 `f2244773…`; `audio_quality_gpu_test`):

- **Inputs.** The four 16 kHz clips, and lights and library at 24, 44.1 and
  48 kHz ([`inputs/`](inputs/): the 44.1 and 48 kHz files are soxr VHQ
  upsamplings of the 24 kHz originals, generator `rates`). The native side
  resamples each file itself. Transformers reads the reference pipeline's
  16 kHz of the same file (soxr HQ, librosa's default).
- **Scores.** The ground-truth transcript is teacher-forced as the
  assistant's answer through the chat route's own path, with the BF16 GGUF
  decoder, against transformers in F32. The bound on each input is
  transformers' own BF16-vs-F32 spread there:
  - mean |Δnll| 0.0012–0.0104;
  - top-1 agreement at least BF16's.

  The rendered token IDs must equal transformers' (audio rows aside).
- **WER.** The greedy transcript from `/v1/audio/transcriptions` (the
  served Q8_0 decoder), against the clip's ground truth. The bound is the
  worse of transformers' F32 and BF16 WERs plus their own WER apart:
  - lights and garden 0;
  - library 0.037 ("9" for "nine");
  - forecast 0.044.

  Transformers' transcripts are in the golden's
  [`settings.json`](../m35-p4-audio-hft/golden/settings.json).
- **Reference.** [`../m35-p4-audio-hft/golden/`](../m35-p4-audio-hft/golden/),
  kept on the Sparks with the other P4 goldens.

**Second pre-registration** ([`bounds-p4b2.json`](bounds-p4b2.json), by
[`bounds_p4b2.py`](bounds_p4b2.py) from references alone before any native
run of its gates, SHA-256 `5d0706c2…`; review S1/S2):

- **`card`.** The route's own prompt (the model card's ASR prompt before
  the clip), on the ten inputs: teacher-forced scores (mean |Δnll|
  0.0020–0.0119, top-1 agreement at least BF16's) and the route's
  transcript through the cohort (WER: lights and garden 0, forecast 0.044,
  library 0.111, the card's digits, "5" and "3", counting against the
  spelled ground truth as transformers' own do). References: transformers'
  card-prompt runs in F32 and BF16 (`p4b-refs2`), packed as
  [`../m35-p4-audio-hft2/golden/`](../m35-p4-audio-hft2/golden/)
  (`p4b-pack2`).
- **`follow`.** Library asked after an earlier turn (lights, its ground
  truth the answer): scores (mean |Δnll| 0.0149, agreement at least 28 of
  32) and the continued conversation's transcript (WER 0.111).
- **`regenerate`.** Lights and library re-sent unchanged (their turn
  checkpoints restored), alone and joined with a text peer, and their
  ground truths teacher-forced from a restored turn: each within its card
  bounds.
- **`batched`.** Lights and library in one cohort, and library beside a
  text prompt: each within its card WER bound.
- **`long`.** The 41.5 s clip
  ([`inputs/garden+forecast.wav`](inputs/), generator `long-clip`) both
  ways, each window in its own wrap and the clip in one. Transformers
  truncates at 30 s, so the reference is llama.cpp's mtmd (`p4b-refs3`:
  `llama-mtmd-cli`, Q8_0, one wrap, the card prompt), WER 0.0145 against
  the joined ground truths. The bound is 0.0290: mtmd's WER plus
  transformers' card spread on the two halves. The lower WER chooses the
  wrap (a tie: mtmd's). The mapping states mtmd's (`wrap` `clip`) until the
  run confirms or overturns it.

These are the deciding gates for resampled input (the plan's P4b item;
P4a's tower-row v2 stays provisional).

**Gate runs** (spark-b, on main with X3's patch 0017: `p4b-gate1b`,
`p4b-gate2b`, `p4b-gate4`; scratch `gate4.out`):

| Gate | Result |
| --- | --- |
| `bounds-p4b.json` WER (P4b's first prompt, the cohort) | pass, all ten (lights, garden 0; library 0.037; forecast 0.044) |
| `bounds-p4b2.json` card WER: fresh, regenerated alone and joined, batched (two clips; a clip beside text) | pass, every case at its bound or under |
| follow-up turn: scores (0.00252, bound 0.01494; agreement 29, bound 28) and WER (0.111) | pass |
| long clip A/B: each window 0.0145, one wrap 0.0145 (mtmd 0.0145, bound 0.0290) | pass; the tie takes mtmd's one wrap, the mapping's `wrap` `clip` |
| card scores, the 16 kHz clips and lights at every rate, fresh and restored (restored equal to fresh) | pass |
| card scores, resampled library | **fail**, superseded by the re-gate below: 24 kHz 0.00825 (bound 0.00471), 48 kHz 0.00660 (bound 0.00617); 44.1 kHz passes (0.00995, bound 0.01186) |
| `bounds-p4b.json` scores, the 16 kHz clips and lights at every rate | pass |
| `bounds-p4b.json` scores, resampled library | **fail**, superseded by the re-gate below: 24 kHz 0.00379 (bound 0.00376), 44.1 kHz 0.00333 (bound 0.00265); 48 kHz passes |

Every rendering equals transformers' (audio rows aside), and every top-1
agreement meets its bound. The four failures are all library through a
resampler, against a bound of transformers' BF16-against-F32 spread on soxr
HQ's 16 kHz, while the native side encodes its own resampler's: the bound
held no resampler variance. The re-gate below replaces those two score
gates on resampled input: `audio_quality_gpu_test` gates resampled scores
through `bounds-p4b3.json` only and prints the superseded numbers.

**Resampled-score re-gate** ([`bounds-p4b3.json`](bounds-p4b3.json), by
[`bounds_p4b3.py`](bounds_p4b3.py) `spread`, SHA-256 `26d64e7f…`,
written from references before anything it governs ran; then
[`bounds-p4b3-measured.json`](bounds-p4b3-measured.json), `measure`,
`0c755c4e…`, derived by that file's rule before the native run). It covers
the six resampled inputs and both prompts:

- **(b) Resampler quality** (transformers alone; `p4b-rg-refs1`,
  `p4b-rg-refs2`; `resamplers` and the harness
  `benchmarks/audio_resample_dump.cc`). Two 16 kHz versions of a clip are
  compared by the mean \|Δ log-prob\| of transformers' F32 teacher-forced
  answer. Our resampler's distance to soxr HQ against the largest distance
  between two reference resamplers (soxr HQ, soxr VHQ, resample_poly):
  **12 of 12 pass**. Short prompt: 0.0002–0.0034 against 0.0042–0.0067.
  Card prompt: 0.0010–0.0059 against 0.031–0.040. In most cases ours is
  closer to soxr HQ than soxr VHQ is, so the resampler is fine on quality.
- **(a) The model path** (`p4b-gate5`;
  `AudioQualityGpu.ResampledScoresWithinTransformersOwnSpreadOnOurResampling`).
  Native against transformers fed our resampler's own 16 kHz
  ([`../m35-p4-audio-hft3/golden/`](../m35-p4-audio-hft3/golden/)), within
  transformers' BF16-vs-F32 spread there: **11 of 12 pass**, every top-1
  agreement and rendering too. Card-prompt library at 44.1 kHz fails:
  0.00488 against 0.00253. That bound is one BF16 run's spread and the
  outlier among its siblings: the same clip and prompt at 24 and 48 kHz have
  spreads of 0.0107 and 0.0132. The native score on that input passes every
  other truth: the short prompt (0.00074 against 0.00556), and
  bounds-p4b2's soxr HQ truth on the card prompt (0.00995 against 0.01186).
  The pre-registered bound is not loosened.

**Accepted exception** (orchestrator, 2026-11-07, under rule 3: bounds and
their exceptions are the agent's judgment, written down). The card prompt's score
on library at 44.1 kHz is recorded as a failed case, not re-gated after
the fact. It is accepted on this evidence:

- its bound is one BF16 run's spread, an outlier beside its sibling rates;
- the same input passes the short prompt and bounds-p4b2's soxr HQ truth;
- every WER gate passes;
- the resampler's quality passes 12 of 12.

With it, E4B audio is served. Follow-up for future audio gates: estimate
the precision spread from more than one sample (pooled across rates, for
example), pre-registered. The test lists the case by prompt and input,
prints it against its bound, and asserts it against the truths it passes
(the short prompt in the same loop, and bounds-p4b2's soxr HQ card bound).
On the merged tree (main `d1086596`, with D1 and T9) every `AudioQualityGpu`
test passes (`p4b-r6-quality`, 7 of 7; the accepted case 0.00995 against
soxr HQ's 0.01186), as do the touched gpu/models tests (`p4b-r6-gpu`, 58 of
58) and the CPU set (`p4b-r6-cpu`, 757 of 757).

**Read the bounds with care.** They are transformers' spread on
low-entropy answer positions (15 to 105 an input), and they are tight. A
failure has to be read for whether it measured agreement or quality
before anything is refused (rule 11).

## Multi-sample precision spreads (AUDIO-G)

The accepted exception's lesson: one BF16 run on one clip is a poor
estimate of a precision spread (library at 44.1 kHz, card prompt: 0.00253
beside its siblings' 0.0107 and 0.0132). [`bounds-p4b4.json`](bounds-p4b4.json),
by [`bounds_p4b4.py`](bounds_p4b4.py) from transformers alone before any
native run (rule in the file), estimates it from many samples.

- **Clips.** Twelve more ([`inputs/spread/`](inputs/spread/): `sp01`..`sp12`,
  Kokoro voices `af_bella`, `am_adam`, `af_nicole`, `am_michael`, `af_sarah`,
  `am_eric`, `af_sky`, `am_puck`, `af_alloy`, `am_liam`, `af_nova`, `am_onyx`;
  4 to 13 s; 17 to 49 scored positions each). Generator `spread-clips`.
- **Arms** (`hf-spread`, both prompts, `spg-*` runs): F32 eager (the truth)
  twice, F32 with sdpa text attention, BF16 eager twice, BF16 sdpa. The audio
  tower has no sdpa path in transformers 5.22.1, so sdpa is the decoder's
  only. Golden: [`../m35-p4-audio-hft4/golden/`](../m35-p4-audio-hft4/golden/)
  (`pack-hft4`; the tensors stay on the Sparks).
- **Repeats and kernels.** Every repeated run is byte-for-byte equal (distance
  0), and eager and sdpa agree to 0.00000 on all 24 cases: this stack adds no
  run-to-run or attention-kernel variance. The spread is BF16-vs-F32 alone.
- **Measured spreads** (mean |Δ log-prob| of the answer, BF16 against F32):

  | Prompt | New clips (12) | Pool (22) mean / sd / largest |
  | --- | --- | --- |
  | short | 0.0024 to 0.0176 | 0.0082 / 0.0048 / 0.0176 |
  | card | 0.0026 to 0.0384 | 0.0099 / 0.0083 / 0.0384 |

  The pool adds the four 16 kHz clips (`bounds-p4b.json`, `bounds-p4b2.json`)
  and the six resampled inputs (`bounds-p4b3-measured.json`). Within one
  prompt the spread varies 5x to 15x between clips: single-clip bounds were
  too tight about as often as chance allows.
- **Rule.** Score bound: the larger of the input's own spread and the largest
  of the other 21 samples (leave-one-out; the pool is not 22 independent draws,
  the resampled inputs share two base clips, so it is a conservative extreme,
  not a probability). Top-1 agreement: at least the smaller of its own BF16
  count and the floor of positions times the pool's lowest fraction (0.89
  short, 0.78 card: loose by design, the score bound carries the power). WER:
  the twelve clips as a corpus, at most the arms' largest error count plus one
  word (corpus WER 8 of 276 short, 12 of 276 card in every arm; the card's
  digits against the spelled truth are most of them).
- **Review.** A sonnet review found the own-spread term vacuous when the
  clip is in its own pool (fixed: leave-one-out), the WER gate with no margin
  for the served Q8_0 decoder (fixed: +1 word) and the accepted-exception
  assertion circular (fixed: it uses the input's leave-one-out largest).
- **Native gates** (`AudioQualityGpu.SpreadClipScoresWithinThePooledSpread`,
  `.SpreadClipTranscriptsCorpusWerWithinTransformersArms`, and a pooled
  assertion in the accepted case): see "Native results" below.

### Native results (AUDIO-G, 2026-11-20)

Job `audiog-q2` on `spark` (`--gpu-functional --mem 60G`, spark-native, this tree; bounds
`bounds-p4b4.json` sha256 `f138b984…`, pre-registered before the run). Every case passes; no
pre-registered number was changed.

| Gate | short prompt | card prompt |
| --- | --- | --- |
| Mean \|dNLL\| per clip (12 clips) | 0.00018-0.00358, bound 0.01759 | 0.00010-0.00304, bound 0.03838 |
| Top-1 agreement | every clip at or above its bound (sp03 at the bound, 24/24) | every clip at or above (sp03 at the bound, 21/21) |
| Tokens differing from the solo run | 0 on every clip | 0 on every clip |
| Corpus WER (276 words) | 0.0290 (8 words), bound 0.0326 | 0.0435 (12 words), bound 0.0471 |

`SpreadClipScoresWithinThePooledSpread` and `SpreadClipTranscriptsCorpusWerWithinTransformersArms`
passed, as did the earlier bounds files' cases in the same run. Native WER equals the transformers
arms' word errors (digits against spelled-out truth). As noted above, most clips share one score
bound because one outlier clip sets the pool maximum; native sits 5-100x under it, so the gate
is loose by design, not close. The shared `-LE 'models|timing'` set was not run for this slice:
its queued job timed out in the spark queue before starting, and the slice changes only this
`models` test, reference tooling and docs.

## The safetensors audio tower (AUDIO-2)

Gemma 4 E4B's audio tower imports from the release's own safetensors
(`google/gemma-4-E4B-it@ee0ef602`, `model.audio_tower.*` and
`model.embed_audio.*`) with `llmp import SOURCE --component audio`, beside the
mmproj's path. The two are the same recipe body
([`audio_conformer_recipe.inc`](../../../src/spec/mappings/audio_conformer_recipe.inc)),
each source dialect naming its own tensors and keys (`AudioClipMapping`, GGUF;
`AudioGemma4Mapping`, safetensors).

- **What differs from the mmproj, tensor for tensor.** All 752 tensors of the
  release's tower were compared with the mmproj's (a script over both files'
  headers and bytes, 2026-11-21): the matrices, norms, convolution kernels, the
  output projection, its bias, the embedder and the clamp scalars are the same
  values (the mmproj holds the BF16 ones widened to F32 where it says F32).
  Three conventions differ: `per_dim_scale` is the raw parameter (the mmproj has
  `softplus(per_dim_scale)`: maximum difference 1.5e-8, F32's rounding); the
  depthwise taps are `[channels, 1, taps]` (the mmproj's `[channels, taps]`);
  and the norm names the mmproj swaps (`conv_norm`/`norm_conv`, llama.cpp's own
  comment) are HF's.
- **The fold.** `attn.softplus_scale` (spec catalog; `FoldRule` of the
  safetensors mapping, `imported`) is a role's derived value
  (`attention.relative`'s `query_scale`, flag `softplus_scale`): the importer
  routes `per_dim_scale` through `softplus` once, in binary64 with one rounding
  to F32 (`max(x, 0) + log1p(exp(-|x|))`), stores it F32, records the fold
  (artifact `fold` transformation over the twelve tensors; the stage carries it;
  the recipe's flag is cleared) and leaves the GGUF's already-converted values
  alone (no fold recorded there: that artifact is unchanged). A raw scale left
  to the graph (flag set, no fold) computes `softplus` on device; both set is an
  error. The fold is tested on sixteen words against Python's `math`
  (`ImportTransformsTest.SoftplusMatchesPythonOnBf16Words`), and the fold's
  role-level application and allowed-fold filter by
  `ImportParameterFoldsTest.SoftplusScaleFoldHonorsTheMappingsAllowedFolds` (CPU).
  A differing attention (another chunk size, a right context or activation)
  refuses at import because the recipe's condition is false, not for a
  projector type.
- **The convolution layout.** `conv.depthwise`'s `kernel` role declares the
  squeeze of a unit axis (`ImportTransform::squeeze_*`, the role's, never the
  architecture's) and is a small parameter: HF's `[C, 1, K]` BF16 is stored
  `[C, K]` F32 (the same bytes, widened exactly), as every f32_read parameter is.
- **Geometry.** `config.json`'s `audio_config` where it states it (width, blocks,
  heads, `rms_norm_eps`, the residual weight, the soft cap, the attention's left
  context); the tensors where not (the feed-forward width, the projected width
  and the 128 mel bins, which two stride-2 convolutions tie to the folded
  width). The recipe is this tower only when the attention is exactly the one it
  computes (`attention_chunk_size` 12, `attention_context_right` 0, SiLU): any
  other refuses at import.
- **Import test** (`ImportAudioModelsTest.Gemma4SafetensorsTowerStoresTheCheckpointsValues`,
  a `models` test): every stored tensor is the checkpoint's bytes, or its exact
  widening, or (the scales) `softplus` of it in long double to within F32's
  last place; one recorded fold over twelve tensors, none in the source folds.

### Gate

The gates are AUDIO-G's and the bounds the same, pre-registered earlier and
unchanged (`bounds-p4.json` sha256 `f556d767...`, `bounds-p4b4.json` sha256
`66b69583...`): the tests take the tower from the safetensors artifact when
`LLMP_AUDIO_TOWER=safetensors` (`tests/support/audio_golden.h`), the decoder and
the truth unchanged. Artifact `9e722ce4...955d` (spec `ea040fe9...a424`,
inventory `d01dbdf8...39a1`, 272 tensors, container `safetensors`,
architecture `gemma4`; sources `google/gemma-4-E4B-it@ee0ef602`: `config.json`,
`model.safetensors` 15,992,595,884 bytes, tokenizer, template and processor
files), imported with `llmp import SOURCE --component audio` from the pinned
NAS checkpoint on `spark-b` (2026-11-21, spark-native, this tree).

- **Encoder** (`AudioEncoderGpu.TowerMatchesTransformersWithinItsPrecisionSpread`,
  `spark-b`, `--gpu-functional`): the tower against transformers' F32 rows, every
  window inside its bound, the host path and the resampled path included. Rel RMS
  / least cosine (bound): lights 0.0020 / 1.0000 (0.0079 / 0.9998), library
  0.0024 / 0.9999 (0.0331 / 0.9401), forecast 0.0023 / 0.9998 (0.0171 / 0.9781),
  garden 0.0141 / 0.9571 (0.0313 / 0.8019), garden + forecast's second window
  0.0022 / 1.0000 (0.0094 / 0.9987); resampled lights 0.0204 / 0.9937 (0.0213 /
  0.9932), resampled library 0.0631 / 0.8295 (0.0645 / 0.8272). The
  tower's weights are the mmproj's (740 of 752 tensors equal, the 12 scales within
  3.6e-8), so the rows are expected to be the GGUF tower's; no row-for-row
  comparison with it was run.
  `AWindowDoesNotDependOnItsBatchPeer` passes.
- **Pooled scores** (`SpreadClipScoresWithinThePooledSpread`, 12 clips, both
  prompts): mean |dNLL| 0.00016-0.00339 (short, bound 0.01759) and 0.00039-0.00483
  (card, bound 0.03838) a clip, top-1 agreement at or above its bound on every clip,
  0 tokens differing from the solo run on every clip.
- **Corpus WER** (`SpreadClipTranscriptsCorpusWerWithinTransformersArms`):
  short prompt 0.0290 (8 of 276 words, bound 0.0326), card prompt 0.0435 (12 of
  276, bound 0.0471): the same counts as AUDIO-G's run with the GGUF tower.
- **Approval** `gemma-4-e4b-it-audio-safetensors` (`src/runtime/approvals.cc`):
  the artifact's inventory, spec, the seven source receipts and the fold record
  (`attn.softplus_scale` over 12 tensors, digest `60eec302...`);
  `AudioEncoderGpu.TheImportedTowerIsTheApprovedOne` and `ApprovalsModels` pass.
- **Not a gate result, found on the way.** The first native run failed before any
  bound was read: `conv.spatial` without a bias took only an F32 kernel and the
  checkpoint's subsampling kernels are BF16 (the mmproj's F32 are the same values
  widened), so the tower refused to build. The component now widens a BF16 bias-free
  kernel with an exact convert (a few KiB; the artifact is unchanged).
  The first corpus-WER run, at `--mem 40G`, stopped at "diagnostic budget cap exceeds the
  ordinary dynamic budget" (a sizing of the job, not of the test; AUDIO-G's `--mem 60G`
  runs it) and was rerun at 60G.

## Not done

- **Multi-sample precision spreads:** done (AUDIO-G).
- **The safetensors audio tower:** done (AUDIO-2, above), for E4B. E2B's tower
  (`google/gemma-4-E2B-it`) maps the same way and is not staged or gated here
  (no E2B reference run).
- **Audio beside images in one model:** done (slice AUDIO-3,
  [report](../m35-audio3/README.md)): `encoder` is a typed list, one encoder a
  media kind, gated against transformers on ten image+clip turns.
- **FLAC, MP3 and Ogg decoding.** No permissive decoder is admitted to the
  source lock yet; these containers are refused honestly.
- **E4B's vision tower:** done (AUDIO-3): clipped linears as `T()` parameters
  on `projection.spatial`, the standardization conditional on `v.std_bias`,
  image rows causal in the LLM; approved as `gemma-4-e4b-it-vision-bf16`.

### Audio beside images (AUDIO-2 survey, not implemented)

Built in slice AUDIO-3 as the survey describes (results:
[`../m35-audio3/README.md`](../m35-audio3/README.md)). One correction: the
span rule came from llama.cpp mtmd's (causal for 1536- and 2560-wide LLMs),
which every archived Gemma 4 release's `use_bidirectional_attention` agrees
with. The survey as written before the slice:

- **E4B's vision tower is two things away from the 26B/31B recipe**
  (`vision_siglip.cc`, `gemma4v`). The release's `vision_config` has
  `standardize: false` (no `std_bias`/`std_scale`: the recipe's standardize
  step must be conditional on the tensors) and every linear is clipped
  (`use_clipped_linears`; 16 blocks of Q/K/V/O/gate/up/down, each with the four
  clamp scalars, the audio tower's mechanism: `T()` parameters on
  `projection.spatial`). Its text decoder has `use_bidirectional_attention:
  null`, so its image rows attend causally in the LLM (`span_layers` `none`),
  not the 26B/31B's `windowed`; a GGUF mmproj states neither, so the safetensors
  release (as for the audio tower) is the source that says it. Measured:
  `llmp import mmproj-BF16.gguf --component vision` on the E4B mmproj refuses at
  its first clamp scalar ("a component tensor its image mapping neither reads
  nor leaves out"), on the workstation's `cpu` build.
- **No reference exists yet for E4B images.** `tools/reference/vision_hf_gemma4_golden.py`
  has run for the 26B/31B releases; the tower's gate is its F32 against its BF16
  (the truth's own spread), as the audio tower's was.
- **A model with two encoders is the larger change.** `ModelEntry::encoder`
  (`config/node_config.h`), `VisionLlm`'s one `VisionEncoderBuild`/`VisionContract`
  (`runtime/engine_vision.h`), `ComponentVisionEncoderBuild` and its two call
  sites (`serving.cc`, `component_build_pipeline.cc`), the chat parts' routing
  and refusals (`service_request.*`, `service_backend.cc`, `api_dispatch.cc`,
  `api_stream.cc`) and the media keys and spans in `BeginMediaPrompt` all assume
  one media kind a model. A prompt with both needs: both towers' stages loaded
  and typed-executed per request, each clip's and image's rows keyed and spanned
  in prompt order (image rows beside audio rows in one history), the
  per-layer-input side rows (`media_token`) for both kinds, and the media
  report carrying both `llmp.images` and `llmp.audio`. Anything it cannot
  compute stays a 400 (an audio part to a model without the audio stage, an
  image part to one without the image stage: already so).
- **The gate** is a request with one image and one clip, teacher-forced against
  transformers on real weights (F32 truth, BF16 spread by the AUDIO-G rule on
  new samples), plus the exact invariants (no cross-request leak at a fixed
  composition, a part's rows byte-identical beside either peer).
