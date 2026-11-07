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

The E4B text decoder is not supported yet: its per-layer input embeddings
and KV-shared layers are refused by `spec/mappings/gemma4.cc`. It is a
separate slice (F16). The teacher-forced score gate, transcription with its
WER, chat `input_audio`, `/v1/audio/transcriptions`, the `llmp.audio`
report and batching beside text and image requests all follow as **P4b**,
once F16 and this part have landed. See "Not done" below.

## Inputs and pins

| Item | Identity |
| --- | --- |
| Tower | `unsloth/gemma-4-E4B-it-GGUF@bfc15c382204943c3a8fff0c750b94ae2364d7a3`, `mmproj-BF16.gguf`, from the archive. It is imported here with `llmp import … --component audio` by the `clip_audio` mapping, giving artifact `7b534e8f…` |
| Truth | `google/gemma-4-E4B-it@ee0ef6023621cff504d758262d4e04895a5af4a2` (`model.audio_tower.*`, `model.embed_audio.*`; `processor_config.json`'s feature extractor) |
| Clips | [`inputs/`](inputs/), spoken by Kokoro-82M (`hexgrad/Kokoro-82M@f3ff3571…`, voice `af_heart`, Apache-2.0) from texts written for this slice. Their ground truth is [`transcripts.json`](inputs/transcripts.json). Each clip was synthesized at 24 kHz and resampled to 16 kHz by soxr VHQ as 16-bit PCM: `lights` (3.8 s), `library` (9.2 s), `forecast` (14.7 s), `garden` (26.3 s). `lights.24k.wav` and `library.24k.wav` are the 24 kHz originals. The long clip is garden, 0.5 s of silence and forecast (41.5 s, two windows), assembled by the generator and the tests rather than stored |
| Generator | [`tools/reference/audio_gemma4_golden.sh`](../../../tools/reference/audio_gemma4_golden.sh) and [`.py`](../../../tools/reference/audio_gemma4_golden.py) (`clips`, `resample`, `resample16`, `hf-encode`, `hf-encode-resampled`, `mtmd-encode`, `pack-*`), offline in `llmp-tts-reference:20261103`, `llmp-hf-reference:20261103` (transformers 5.22.1) and `llmp-llamacpp-reference:20261103` (llama.cpp `d8123504`, b11429) |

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

## Not done (P4b and later)

- **The E4B text decoder** (slice F16).
- **Waiting on F16:**
  - the teacher-forced score gate against mtmd/transformers;
  - transcription text and WER against the reference and the clips'
    ground truth;
  - serving: chat `input_audio` (and Anthropic's equivalent, if one
    exists), `/v1/audio/transcriptions`, the `llmp.audio` report of the
    applied resample and split, and audio batching beside text and image
    requests.
- **FLAC, MP3 and Ogg decoding.** No permissive decoder is admitted to the
  source lock yet; these containers are refused honestly.
- **The safetensors audio tower.** Only the mmproj is mapped. The
  safetensors tower needs `softplus(per_dim_scale)` folded at import and
  its convolution layout.
- **E4B's vision tower.** It is not needed until the model is served. Its
  clamps now have a home (`projection.spatial`), but it lacks
  `std_bias`/`std_scale`, and its recipe is not written.
