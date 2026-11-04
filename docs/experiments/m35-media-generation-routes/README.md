<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Media Generation HTTP Routes (Spike 36)

> **Status (slice 0h, 2026-11-03):** Request parsing, bounds and the `/v1/videos` job lifecycle (`VideoJobStore`) exist (`src/runtime/api_media.cc`, `src/runtime/api_video_jobs.cc`). Since slice 0g `/v1/audio/speech` and `/v1/videos` refuse every model with `400` (no speech or video pipeline exists), and `/v1/images/edits` is refused; only `n = 1` text-to-image on `Qwen-Image-2.1` produces output. Slice 0e charges retained MP4s with a refusing charge and fails unfunded jobs.

This experiment report documents the design, implementation, and empirical verification of the M3.5 plan item **"Media Generation HTTP Routes (`/v1/images/generations`, `/v1/images/edits`, `/v1/audio/speech`, `/v1/videos`)"** (`docs/plan.md` lines 2254–2305; Spike 36; `docs/decisions.md` D-101 and D-102).

## Governing Architecture & Design Choices

1. **`POST /v1/images/generations` and `POST /v1/images/edits` (D-101, D-102):**
   - Supports OpenAI-compatible image requests alongside vLLM-Omni diffusion extensions:
     - `num_inference_steps` / `steps` (`1..200`)
     - `guidance_scale` / `true_cfg_scale` / `cfg_scale` (non-negative float)
     - `negative_prompt`
     - `seed`
     - `background`: `"auto"` | `"transparent"` | `"opaque"` for Ming-Image 4-channel RGBA PNGs
     - `response_format`: `"b64_json"` | `"png"` (`"url"` is explicitly refused with 400)
   - Dimensions are adjusted automatically via `model::ParseAndAdjustImageSize`:
     - Default limits: granule 16, max_side 2048, max_pixels $2048 \times 2048$.
     - Preserves aspect ratio when scaling down oversized dimensions (e.g. `"4096x2048"` $\to 2048 \times 1024$).
     - Rounds down to multiples of 16 (e.g. `"1000x500"` $\to 992 \times 496$), logging the adjustment and never rejecting valid aspect ratios.
     - Refuses only malformed or non-positive sizes (e.g. `"invalid"`, `"0x500"`).
   - `/v1/images/edits` ingests reference image(s) (string or array of base64/data-URIs) and optional `mask` image, pre-decode validating headers via `model::InspectImageHeader`.
   - PNG output formatting via `EncodeImageAsBase64Png`, supporting both 3-channel RGB and 4-channel RGBA (for transparent backgrounds).

2. **`POST /v1/audio/speech` (D-101, D-102):**
   - OpenAI-compatible TTS intake: `model`, `input`, `voice`, `response_format` (`"wav"` or `"pcm"`), `speed` (`0.25..4.0`), `stream`.
   - Breeze-TTS-2 / Qwen3-TTS extensions:
     - `instructions`: Voice design / style prompt.
     - `reference_audio`: Voice cloning sample (base64 or data-URI), pre-decode validated with `model::InspectWavHeader` (checking RIFF/WAVE header, sample bounds, and duration limits).
   - Audio synthesis response encoding via `model::EncodeWavPcm16`, producing standard 24 kHz 16-bit mono WAV streams/files.

3. **Asynchronous Video Jobs (`/v1/videos`):**
   - Ingests `POST /v1/videos` with `model`, `prompt`, optional conditioning `image` (validated via `model::InspectImageHeader`), `size` adjusted via `model::ParseAndAdjustImageSize` (default $832 \times 480$), `num_frames`, `fps`, `num_inference_steps`, `guidance_scale`, and `seed`.
   - Async job lifecycle tracked in `VideoJobStore` across states `kQueued`, `kRunning`, `kCompleted`, `kFailed`, `kExpired`.
   - **Retention Policy:** Enforces D-101 / plan line 2289 requirement (explicit delete or configurable retention window starting on terminal completion):
     - `GetContent` shares funded ownership of the stored MP4 bytes across downloads while the job remains in `VideoJobStore`.
     - `DeleteJob` and `PruneExpired(now_epoch_s)` erase expired or deleted terminal jobs and release their funded memory once all in-flight responses finish.
   - Routes:
     - `POST /v1/videos`: Creates job, returns status JSON with `id` (`video_...`) and state `queued`.
     - `GET /v1/videos/{id}`: Returns status JSON including state, dimensions, frame count, fps, and `content_available` flag.
     - `GET /v1/videos/{id}/content`: Returns `Content-Type: video/mp4` binary stream while the completed job remains within its retention window (`DeleteJob` or TTL expiry reclaims the stored payload).
     - `DELETE /v1/videos/{id}`: Cancels and removes the job from the store.

4. **Engine & Server Integration:**
   - Server `Screen` admits media routes and video subpaths (`GET /v1/videos/{id}`, `GET /v1/videos/{id}/content`, `DELETE /v1/videos/{id}`).
   - Direct handling of video queries and creation in `OnRequest` without holding model turn queues.
   - Non-text models (`chat == false` in `ModelInfo`) are permitted on media routes (`image_gen_route` and `audio_speech_route`) while remaining disallowed on text completions.
   - Media generation requests bypass cooperative multi-turn text scheduling in `look`, `replacement`, and `next` dispatchers.

## Implementation Structure

- **`src/runtime/api.h` & `src/runtime/api.cc`**:
  - `ImageGenerationRequest`, `ImageGenerationResult`, `ParseImageGenerationRequest`, `EncodeImageAsBase64Png`, `FormatImageGenerationResponse`.
  - `AudioSpeechRequest`, `ParseAudioSpeechRequest`, `EncodeAudioSpeechWav`.
  - `VideoJobRequest`, `VideoJobState`, `VideoJobStatus`, `VideoJobStore`, `ParseVideoJobRequest`, `FormatVideoJobStatus`.
  - `Base64Encode` and `Base64Decode` utilities.
- **`src/runtime/api_server.h` & `src/runtime/api_server_internal.h`**:
  - Added `GenerateImages` and `SynthesizeSpeech` virtual hooks to `api::Backend`.
  - Added media routing flags and fields to `Server::Parse` and `Server::Pending`.
  - Added `VideoJobStore video_jobs_` to `Server`.
- **`src/runtime/api_connection.cc`**:
  - Updated `Server::Screen` to route media requests.
  - Handled `/v1/videos` endpoints directly in `Server::OnRequest`.
  - Configured `channel->id` prefixes (`img-` and `aud-`), disabled streaming, and moved media requests into `Pending`.
- **`src/runtime/api_dispatch.cc`**:
  - Dispatches `pending.image_gen` to `backend_.GenerateImages(...)`.
  - Dispatches `pending.audio_speech` to `backend_.SynthesizeSpeech(...)`.
  - Bypasses text cooperative decoding cohorts for media requests.
- **`tests/unit/api_test.cc`**:
  - Added `FakeBackend::GenerateImages` and `FakeBackend::SynthesizeSpeech`.
  - Implemented `ApiMediaRoutes` unit test suite covering image generation, image edits, audio speech, and video job lifecycle.
  - Implemented `ServerTest` integration tests covering HTTP exchanges for all media routes.

## Verification Evidence

### 1. Unit Tests (`tests/unit/api_test.cc`)

All media routes unit and integration tests passed:
- `ApiMediaRoutes.ImageGenerationRequestParsingAndAdjustment`: Verified dimensions rounding down to multiples of 16 (`1000x500` $\to 992 \times 496$), oversized scaling (`4096x2048` $\to 2048 \times 1024$), vLLM-Omni parameters, Ming-Image 4-channel transparent PNG base64 encoding and header validation, refusal of malformed sizes and refusal of `response_format: "url"`.
- `ApiMediaRoutes.ImageEditRequestParsing`: Verified base64/data-URI reference image parsing, mask parsing, multi-image array input, and refusal of missing or invalid image headers.
- `ApiMediaRoutes.AudioSpeechRequestParsing`: Verified Breeze-TTS-2 / Qwen3-TTS `instructions` and `reference_audio` WAV header intake, 24 kHz WAV response encoding (`EncodeAudioSpeechWav`), and refusal of invalid WAV headers or out-of-range speed.
- `ApiMediaRoutes.VideoJobStoreLifecycle`: Verified job creation, status querying, completion, repeated content downloads during the retention window, and explicit delete / TTL expiry reclamation.
- `ServerTest.ServesImageGenerationsAndEdits`: Verified HTTP exchange against the test mock `FakeBackend` for `POST /v1/images/generations` and `POST /v1/images/edits` (in production `NodeBackend`, `Qwen-Image-2.1` serves `n = 1` non-edit `/v1/images/generations`, while edits and `n > 1` return `400` until `C8` lands).
- `ServerTest.ServesAudioSpeechSynthesis`: Verified HTTP exchange against the test mock `FakeBackend` for `POST /v1/audio/speech` (production `NodeBackend` returns `400` until speech component pipelines land under `C8`).
- `ServerTest.VideoJobLifecycleRoutes`: Verified HTTP flow against the test mock `FakeBackend` for `POST /v1/videos` (including immediate `400` refusal when targeting a non-video model), `GET /v1/videos/{id}`, `GET /v1/videos/{id}/content` (repeated fetch within retention window), and `DELETE /v1/videos/{id}` (production `NodeBackend` returns `400` until video component pipelines land under `C8`).

### 2. Static Audits

- `python3 tools/llmp_headers.py`: Verified header and license consistency.
- `python3 tools/llmp_boundaries.py`: Passed (0 boundary violations).
- `git diff --check`: Clean (no whitespace or trailing carriage return errors).
