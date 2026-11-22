<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Slice WH — Whisper-large-v3-turbo Real-Weight Transcription

## Provenance

| Item | Value |
| --- | --- |
| Checkpoint | `openai/whisper-large-v3-turbo@41f01f3fe87f28c78e2fbf8b568835947dd65ed9` (587 F16 tensors, 128 mel bins, 32 encoder layers, 4 decoder layers, 1280 hidden, 20 heads, 51866 vocab, tied `lm_head`) |
| Published artifacts (`llmp import`) | Encoder `b87f61a33e23cac21d7fdfeb84475446731df7de33b554502918de17ba161f41`, Decoder `ba02eb1ad302141a18ef56830e82aec3e43497ca87dd02fe03613cf760ee0cd8`, Composition `57e7a09c4c007e2096661bb273d468aa57dc8593ada1c04baf2368874b1abea8` |
| Host | `spark-b` (`spark-56f5`, NVIDIA GB10, Ubuntu 24.04.5, NVIDIA 580.178.04) |
| HF reference container | `llmp-hf-reference:20261103@sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b` (`transformers=5.22.1`, `torch=2.13.0a0+9186a08b2c.nv26.07`) |
| HF reference job | `wh-hf-ref3` (ticket 3056, `--gpu-functional --mem 8G`, `rc 0`, 2026-11-22) running [`hf_whisper_ref.py`](hf_whisper_ref.py) |
| Native GPU job | `wh-gpu-test8` (ticket 3107, `--gpu-functional --mem 8G`, `rc 0`, `42.11 s`, 2026-11-22) running `ctest --test-dir build/spark-native -R '^unit\.WhisperGpuTest$' --no-tests=error --output-on-failure -V` |
| Native CPU unit job | `wh-cpu-test3` (ticket 3101, `--shared`, `rc 0`, 2026-11-22) running `ctest -R '^unit\.(WhisperTest|SpecStoredTest)\.' --no-tests=error` (`20/20` passed) |
| Audio corpus | `docs/experiments/m35-p4-audio/inputs/` (6 real speech WAV clips, 3.8 s to 41.5 s, 16 kHz and 48 kHz) |

## Real-Weight Comparison vs `transformers` (`WhisperForConditionalGeneration`, F16, greedy)

All 6 real speech clips were transcribed greedily (`temperature=0`, `task=transcribe`, `language="en"`, 30-second windowing) by both Hugging Face `transformers` (`wh-hf-ref3`) and native `llmpalooza` (`wh-gpu-test8`). Every clip produced **character-for-character identical** text between `llmpalooza` and `transformers` (0.0000 WER vs reference across all 6 clips):

| Clip | Audio | Mode | HF `transformers` (`wh-hf-ref3`) | Native `llmp` (`wh-gpu-test8`) | WER vs HF ref | WER vs ground truth | Exact match |
| --- | ---: | --- | --- | --- | ---: | ---: | :---: |
| `lights.wav` | 3.80 s (16 kHz) | `lang=en` | `Please turn off the kitchen lights before you go to bed tonight.` | `Please turn off the kitchen lights before you go to bed tonight.` | `0.0000` | `0.0000` | Yes |
| `lights.wav` | 3.80 s (16 kHz) | `lang=auto` | — | `Please turn off the kitchen lights before you go to bed tonight.` (detected `en`) | `0.0000` | `0.0000` | Yes |
| `library.wav` | 9.18 s (16 kHz) | `lang=en` | `The library opens at 9 in the morning on weekdays. Visitors can borrow up to five books at a time, and returns are due within three weeks.` | `The library opens at 9 in the morning on weekdays. Visitors can borrow up to five books at a time, and returns are due within three weeks.` | `0.0000` | `0.0370` | Yes |
| `library.48k.wav` | 9.18 s (48 kHz -> 16 kHz) | `lang=en` | `The library opens at 9 in the morning on weekdays. Visitors can borrow up to five books at a time, and returns are due within three weeks.` | `The library opens at 9 in the morning on weekdays. Visitors can borrow up to five books at a time, and returns are due within three weeks.` | `0.0000` | `0.0370` | Yes |
| `forecast.wav` | 14.68 s (16 kHz) | `lang=en` | `Tomorrow will start cloudy with a light breeze from the west. By the afternoon, the sun should break through, and temperatures will reach about 22 degrees. Expect a few showers in the evening, so keep an umbrella close if you plan to walk home.` | `Tomorrow will start cloudy with a light breeze from the west. By the afternoon, the sun should break through, and temperatures will reach about 22 degrees. Expect a few showers in the evening, so keep an umbrella close if you plan to walk home.` | `0.0000` | `0.0444` | Yes |
| `garden.wav` | 26.32 s (16 kHz) | `lang=en` | `Every spring my grandmother planted tomatoes, beans, and sunflowers along the back fence. She kept a small notebook where she wrote down the date of each planting, how much rain had fallen that week, and which seeds had come up first. Years later, when we found the notebook in a drawer, it read like a diary of the weather and of her patients. We still plant the same three crops in the same order, and we still argue about whether the sunflowers should go on the left or the right of the gate.` | `Every spring my grandmother planted tomatoes, beans, and sunflowers along the back fence. She kept a small notebook where she wrote down the date of each planting, how much rain had fallen that week, and which seeds had come up first. Years later, when we found the notebook in a drawer, it read like a diary of the weather and of her patients. We still plant the same three crops in the same order, and we still argue about whether the sunflowers should go on the left or the right of the gate.` | `0.0000` | `0.0108` | Yes |
| `garden+forecast.wav` | 41.50 s (16 kHz, 2 windows) | `lang=en` | `Every spring, my grandmother planted tomatoes, beans, and sunflowers along the back fence. ... Tomorrow, we'll start cloudy with a light breeze from the west. ...` | Identical to HF `transformers` | `0.0000` | `0.0290` | Yes |

### Batched Execution (C2), Cold-Start Activation & Isolation

- **Cold-start C2 concurrent batch (`lights.wav` + `library.wav`)** through `NodeBackend::TranscribeAudioBatch`: activates the Whisper model on demand without pre-calling `Server::Activate`, runs both requests together (`1.767 s` functional wall on `spark-b`), and returns transcripts identical to their C1 runs.
- **Per-request error, cancellation, and memory isolation**:
  - Invalid peer (`xx_invalid_lang` -> `400`, corrupt WAV -> `400`) and cancelled peer (`499 cancelled`) run alongside a healthy peer (`language="<|en|>"` normalized to `"en"`) without failing the healthy peer.
  - Host PCM, mel, and chunk encoder buffers are bounded to `<= kMaxSpatialOwners` active windows and charged against `RequestMemory` (`413` when exceeding total capacity, `503` when exceeding currently free budget).
- **API route (`/v1/audio/transcriptions`)**:
  - `NodeBackend::TranscriptionBatchCapacity` exposes the Whisper batch limit (`kMaxSpatialOwners`), and `api::Server` coalesces concurrent `/v1/audio/transcriptions` requests into `TranscribeAudioBatch` (verified in `ServerTest.AudioTranscriptionsBatchConcurrentRequests`).
  - `stream=true` and `timestamp_granularities` are explicitly refused with HTTP `400` (`unsupported_parameter`) in `src/runtime/api_media.cc`.

### Functional Wall Times (Non-Exclusive, Informational Only)

Both `wh-hf-ref3` and native runs used `--gpu-functional` mode (shared host, not exclusive D-085 timing):

- `wh-hf-ref3` (`transformers`, with decoder KV cache): `lights.wav` `1.365 s` (cold), `library.wav` `0.187 s`, `library.48k.wav` `0.198 s`, `forecast.wav` `0.269 s`, `garden.wav` `0.792 s`, `garden+forecast.wav` `1.255 s`.
- Native `llmp` (`wh-gpu-test8`, bucketed full-prefix decoder without KV cache, zero-copy encoder port reuse): `lights.wav` `0.578 s` (`0.590 s` `auto`), `library.wav` `0.755 s`, `library.48k.wav` `0.901 s`, `forecast.wav` `0.817 s`, `garden.wav` `1.438 s`, `garden+forecast.wav` `2.575 s`; cold-start C2 (`lights.wav` + `library.wav`) `1.767 s`.
- Workstation `native` RTX 3080 Ti (`unit.WhisperGpuTest`, `45.37 s` total): cold-start C2 `1.294 s`, clips `0.347 s`–`1.605 s`, identical transcripts and `0.0000` WER vs HF ref.

Note: Adding decoder self-attention/cross-attention KV caching is the clear next step for an exclusive D-085 speed gate against `transformers`.
