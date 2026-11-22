<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 P6a-Base: Qwen3-TTS speaker encoder, voice cloning, and 1.7B variants

The ECAPA-TDNN speaker encoder of `Qwen/Qwen3-TTS-12Hz-0.6B-Base@5d839924` and
`Qwen/Qwen3-TTS-12Hz-1.7B-Base@fd4b2543` as one declarative typed stage over
shared components (`audio.input` with `slaney_magnitude`, `conv.sequence` with
reflect padding and pointwise `MatMul`, `slice.spatial` channel slicing,
`pool.sequence`, `mul.spatial`, `activation.elementwise`), wired into
`EngineSpeech` and `VoiceCache` (`src/runtime/voice.h`) for `/v1/audio/speech`
voice cloning via `reference_audio`, plus verification of the 1.7B variants
(`1.7B-Base`, `1.7B-CustomVoice`, `1.7B-VoiceDesign`).

## Architecture and wiring

- **Declarative mapping** (`src/spec/mappings/qwen3_tts_speaker.cc`,
  `--component speaker_encoder`): maps all 76 `speaker_encoder.*` tensors
  (initial TDNN `blocks.0`, three SE-Res2Net blocks `blocks.1..3` with
  `scale=8` and dilations `2/3/4` under reflect padding, MFA, Attentive
  Statistics Pooling, and final `fc` to `enc_dim`: `1024` for `0.6B-Base`,
  `2048` for `1.7B-Base`). Weights stay in source `BF16` in the artifact/VMM
  and decode on-chip.
- **Log-mel front end** (`src/chat/audio.cc`, `MelStyle::kSlaneyMagnitude`):
  24 kHz, 128 Slaney-norm mel bins, 1024 FFT, 256 hop, reflect padding of 384
  samples, periodic Hann window, `sqrt(|STFT|^2 + 1e-9)`, natural `log(max(x, 1e-5))`.
- **Composition & runtime** (`src/cli/import.cc`, `src/spec/stored.cc`,
  `src/runtime/engine_speech.cc`, `src/runtime/engine_pipeline.cc`,
  `src/components/step.cc`, `src/runtime/llm.cc`):
  `llmp import DIR --speech-codec CODEC_DIR` detects `speaker_encoder_config`
  and composes a 4-stage `kSpeech` pipeline (`talker`, `predictor`, `codec`,
  `speaker_encoder` as typed segment 2 on a `kRequest` edge). `EngineSpeech`
  binds `Qwen3TtsSpeakerEncoder` to `voices_` (`CloningNeeds{.speaker = true}`),
  charges `RequestMemory` for reference audio decode, resampling, and log-mel
  features, caches embeddings in `VoiceCache`, and injects the resolved speaker
  embedding onto the talker prompt's speaker row (`tts_pad_embed + speaker_embed`)
  via causal `PromptMedia` on `Branch::BeginSideStep`.
- **1.7B variants**: `1.7B-CustomVoice` (`spk_id` + `instructions`),
  `1.7B-VoiceDesign` (`tts_model_type == "voice_design"`, no predefined speaker,
  voice driven by `instructions`), and `1.7B-Base` (2048-dim speaker encoder +
  `small_to_mtp_projection` in `qwen3_tts_predictor.cc`) all import and run
  through the same shared pipeline.

## Provenance

- **Host**: `spark-b` (NVIDIA DGX Spark, GB10, `spark-native` build).
- **Upstream reference image**: `llmp-tts-reference:20261103` (`qwen-tts 0.1.1`,
  `transformers 4.57.3`, PyTorch CUDA with `allow_tf32 = False` for F32 truth).
- **Checkpoints** (NAS archive `/mnt/llm/checkpoints/hf/Qwen/`):
  - `Qwen3-TTS-12Hz-0.6B-Base@5d83992436eae1d760afd27aff78a71d676296fc`
  - `Qwen3-TTS-12Hz-1.7B-Base@fd4b254389122332181a7c3db7f27e918eec64e3`
  - `Qwen3-TTS-12Hz-1.7B-CustomVoice@0c0e3051f131929182e2c023b9537f8b1c68adfe`
  - `Qwen3-TTS-12Hz-1.7B-VoiceDesign@5ecdb67327fd37bb2e042aab12ff7391903235d3`
  - `Qwen3-TTS-Tokenizer-12Hz@7dd38ad4e9bad454aae9cd937d0cd577604fe229`
  - Whisper ASR comparator: `openai/whisper-large-v3-turbo@41f01f3fe87f28c78e2fbf8b568835947dd65ed9`
- **Reference audio**: 6.56 s 24 kHz mono English speech WAV (`157,440` samples,
  encoded PCM16 from `~/.local/share/llmp/references/m35-p6a/runs/f32cuda/long.wav.f32`).
- **Spark jobs** (`--owner p6abase`, `~/src/llmp-p6abase`):
  - `p6abase-gpu7` (`--gpu-functional --mem 24G`): `unit.Qwen3TtsBaseGpu` passed 4/4 in `500.90 s` and dumped speaker embeddings and cloned waveforms, then the job timed out at `900.0 s` during the chained docker step (which then ran standalone to completion in `p6abase-ref2`).
  - `p6abase-ref2` (`--gpu-functional --mem 24G`, `rc 0`): standalone upstream PyTorch F32/BF16 speaker encoder comparison, upstream BF16 `generate_voice_clone(..., x_vector_only_mode=True)`, and Whisper `large-v3-turbo` ASR scoring on the dumped outputs.
  - `p6abase-fix-cpu2` (`--shared`, `rc 0`): **140/140** non-GPU unit tests passed (`2.79 s`) across `unit.ComponentsTest` (including `EveryCatalogComponentHasAReferenceAndIsTested` with `pool.sequence`, `mul.spatial`, `conv.sequence` reflect/k=1, `slice.spatial` axis=2, and `activation.elementwise` tanh/sigmoid), `unit.SpeechPrompt`, `unit.SpeechFrames`, `unit.Voice`, and `unit.Audio`.
  - `p6abase-fix-gpu` (`--gpu-functional --mem 24G`, `rc 0`): `unit.Qwen3TtsBaseGpu` **4/4** passed (`527.55 s`) after review fixes, including per-request `ResolveVoice` 499/413 checks and mixed-batch `NodeBackend::SynthesizeSpeechBatch` isolation (200 + 400 + 499 in one batch).

## Results (spark-b, 2026-11-22)

### Speaker encoder vs upstream PyTorch (`extract_speaker_embedding`)

| Model | Dim | Arm | Cosine vs F32 | Rel L2 vs F32 | Max abs vs F32 |
| --- | --- | --- | --- | --- | --- |
| `0.6B-Base` | 1024 | **llmpalooza** | **1.00000000** | **3.63e-4** | **3.47e-4** |
| `0.6B-Base` | 1024 | upstream BF16 | 0.99999541 | 3.23e-3 | 2.06e-2 |
| `1.7B-Base` | 2048 | **llmpalooza** | **0.99999976** | **3.05e-4** | **4.33e-4** |
| `1.7B-Base` | 2048 | upstream BF16 | 0.99999696 | 2.54e-3 | 2.53e-2 |

On both `0.6B-Base` and `1.7B-Base`, llmpalooza's ECAPA-TDNN speaker embedding
is ~8–9x closer in relative L2 and ~58–60x closer in max abs error to the
upstream F32 (TF32-off) truth than upstream's own BF16 run.

### End-to-end voice cloning and 1.7B variants (`unit.Qwen3TtsBaseGpu`)

Prompt: `"Good morning."` (`language="english"`, greedy `temperature=0.0`,
`x_vector_only_mode=True`).

| Test / Model | Result | Frames (samples) | Whisper `large-v3-turbo` ASR |
| --- | --- | --- | --- |
| `Base06BSpeakerEncoderAndVoiceCloning` | PASS | 2038 (3,912,960); upstream BF16 hit `max_new_tokens` (127) | greedy 0.6B x-vector hits max frames on both engines (upstream `"Thank you."`, ours `"you"`); cache hit bit-identical, C2 batching, `RequestMemory` 413 refusal, missing-ref 400 refusal all pass |
| `Base17BSpeakerEncoderAndVoiceCloning` | PASS | 16 (30,720) vs upstream BF16 17 (32,640) | **llmpalooza: `"Good morning."`** (0 WE) / **upstream BF16: `"Good morning."`** (0 WE) |
| `CustomVoice17BWithInstructions` | PASS | whole 1920-sample frames, finite in `[-1, 1]` | `voice="ryan"`, `instructions="Speak warmly and clearly."` |
| `VoiceDesign17BWithInstructions` | PASS | whole 1920-sample frames, finite in `[-1, 1]` | no predefined speaker, `instructions="A calm, warm male narrator voice."` |

## Commands

```bash
# Non-GPU unit tests (p6abase-fix-cpu2, 140/140 passed)
ctest --test-dir build/spark-native --output-on-failure --no-tests=error \
  -LE 'gpu|models|timing' \
  -R '^(unit\.ComponentsTest|unit\.SpeechPrompt|unit\.SpeechFrames|unit\.Voice|unit\.Audio)'

# GPU model tests (p6abase-fix-gpu, 4/4 passed, rc 0)
LLMP_P6A_REF_WAV=$HOME/.local/share/llmp/m35-p6a-base/ref_speech.wav \
LLMP_P6A_BASE_OUT=$HOME/.local/share/llmp/m35-p6a-base/llmp_speech_out \
ctest --test-dir build/spark-native --output-on-failure -V --no-tests=error \
  -R '^unit\.Qwen3TtsBaseGpu$'

# Static checks (workstation)
python3 tools/llmp_headers.py
python3 tools/llmp_boundaries.py
git diff --check
```
