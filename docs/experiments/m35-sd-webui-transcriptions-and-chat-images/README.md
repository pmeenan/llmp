<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Spike 41: Stable Diffusion WebUI Routes, Images in Chat Responses & Audio Transcriptions (`m35-sd-webui-transcriptions-and-chat-images`)

> **Status (slice 0h, 2026-11-03):** Only `txt2img` and chat `message.images` on `Qwen-Image-2.1` (`n = 1`) produce output. `/sdapi/v1/img2img` is refused, and `/v1/audio/transcriptions` parses and bounds its input but `NodeBackend::TranscribeAudio` refuses every model with `400` (slice 0g); `model::DecodeAndWindowWav` is no longer in `src/model`.

## Protocol & Provenance
- **Governing Decisions & Plan Requirements:**
  - `docs/plan.md` lines 2335–2342: Stable Diffusion WebUI API routes (`/sdapi/v1/txt2img`, `/sdapi/v1/img2img`, `/sdapi/v1/sd-models`, `/sdapi/v1/options`) over the shared image generation pipeline for Open WebUI, SillyTavern, and LibreChat; images in chat responses (`message.images` and `delta.images` in OpenRouter's D-046 vocabulary); OpenAI audio transcriptions route (`POST /v1/audio/transcriptions`) with multipart and JSON support, pre-decode WAV header checks, and 30-second windowing.
  - `docs/decisions.md`: D-046 (front-door and client vocabulary parity), D-101 (media pipelines), D-102 (bounded request memory and pre-decode verification).

## Design & Implementation

1. **Stable Diffusion WebUI API Routes (`/sdapi/v1/{txt2img,img2img,sd-models,options}`):**
   - Implemented in `src/runtime/api.{h,cc}`, `src/runtime/api_server.h`, `src/runtime/api_server.cc`, `src/runtime/api_connection.cc`, and `src/runtime/api_dispatch.cc`.
   - `ParseSdWebUiRequest`: Parses Automatic1111 / SD WebUI JSON requests into `ImageGenerationRequest`.
     - Maps `prompt`, `negative_prompt`, `width` & `height` (adjusted via `model::ParseAndAdjustImageSize`), `steps` -> `num_inference_steps`, `cfg_scale` -> `guidance_scale`, `seed` (`-1` -> `nullopt`), and `batch_size * n_iter` -> `n` (clamped to `1..16`).
     - Resolves model checkpoint falling back to `Server::DefaultSdModel()`.
     - Supports `img2img` mode: validates non-empty `init_images` and optional `mask` via `chat::ParseMediaSource` and pre-decode `model::InspectImageHeader` before decoding, refusing corrupt or oversized inputs with 400 Bad Request.
   - `FormatSdWebUiResponse`: Formats SD WebUI response JSON containing `images` array of base64 PNGs, serialized `parameters` echo object, and human-readable `info` string.
   - Model & Options endpoints:
     - `GET /sdapi/v1/sd-models`: Returns list of available image models with Automatic1111 dictionary metadata.
     - `GET /sdapi/v1/options`: Returns current active `sd_model_checkpoint`.
     - `POST /sdapi/v1/options`: Sets current `sd_model_checkpoint` in thread-safe `Server` options store and returns `{}`.

2. **Images in Chat Responses (`message.images` and `delta.images`, D-046):**
   - When `/v1/chat/completions` specifies an image model (`!model->chat`, `model->image`), execution runs `Backend::GenerateImages` with the user prompt extracted from the latest user message instead of refusing with 400 `model_not_supported`.
   - Non-streaming responses: `CompletionJson` wraps generated images into `choices[0].message.images` using OpenRouter's `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}` structure.
   - Streaming SSE responses: Emits assistant role chunk, `ImageChunkJson` chunk with `choices[0].delta.images`, finish chunk with `finish_reason: "stop"`, and `data: [DONE]`.
   - Empty user prompt returns 400 Bad Request.
   - Non-image non-chat models (e.g. `whisper`) remain refused with 400 `model_not_supported` on chat completion routes.

3. **OpenAI Audio Transcriptions Route (`POST /v1/audio/transcriptions`):**
   - Supports both `application/json` (with base64 or data-URI `file`) and `multipart/form-data; boundary=...` (extracting `file`, `model`, `language`, `prompt`, `response_format`, `temperature`).
   - Pre-decode WAV inspection via `model::InspectWavHeader`: validates RIFF/WAVE container, PCM 16/24/32-bit or IEEE float 32-bit format, sample rate, channels, and length, refusing corrupt or malformed audio headers before decoding samples.
   - Automatic 30-second windowing via `model::DecodeAndWindowWav`: decodes audio, downmixes to mono, resamples to 16 kHz, and splits inputs $> 30$ seconds into non-overlapping 30.0-second windows with exact time offsets.
   - `FormatAudioTranscriptionResponse`: Supports `"json"`, `"text"`, `"verbose_json"`, `"srt"`, and `"vtt"` formats with appropriate content-type headers (`application/json`, `text/plain`, `text/vtt`).
   - Wired through `Backend::TranscribeAudio` on `api::Backend`.

## Verification & Test Results

The test suite in `tests/unit/api_test.cc` validates:
- `ServerTest.StableDiffusionWebUiRoutes`:
  - `GET /sdapi/v1/sd-models` returns image models list with Automatic1111 keys.
  - `GET /sdapi/v1/options` and `POST /sdapi/v1/options` get/set active checkpoint.
  - `POST /sdapi/v1/txt2img` parses prompt, negative_prompt, steps, cfg_scale, seed, and returns `images`, `parameters`, and `info`.
  - `POST /sdapi/v1/img2img` validates base64 PNG `init_images`, passes denoising_strength, and refuses missing or corrupted images with 400 Bad Request.
- `ServerTest.ChatCompletionsImageModelNonStreamingAndStreaming`:
  - Non-streaming chat completion targeting image model returns `choices[0].message.images` in OpenRouter format.
  - Streaming chat completion targeting image model returns SSE stream with `delta.images`, finish stop, and `[DONE]`.
  - Empty prompt returns 400 Bad Request.
- `ServerTest.AudioTranscriptionsRoutesAndWindowing`:
  - JSON and multipart/form-data intake with 16 kHz mono WAV.
  - Formats: `json`, `verbose_json` (with task, language, duration, segments), `text`, `srt` (with timestamps `00:00:00,000 --> 00:00:01,000`), `vtt` (with `WEBVTT` header).
  - Invalid WAV header refused with 400 Bad Request and `code: "invalid_wav_header"`.
  - 35-second audio input correctly split into 2 windows (30s and 5s) with accurate start/end segment bounds.
- `ServerTest.RefusesBeforeAnyWork`:
  - Verified non-chat non-image model (`whisper`) correctly refused with 400 `model_not_supported` on chat route.
- All 195 unit tests in `tests/unit/api_test.cc` pass cleanly (195 / 195 passed).
- Header and boundary checks pass cleanly (`boundary check: 772 files, 0 problem(s)`).
