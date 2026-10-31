<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Spike 35: M3.5 Multimodal Chat Content Intake, Inline Data URI Decoding & Media Bounds (`m35-multimodal-chat-intake`)

## Protocol & Provenance
- **Prospective Protocol Hash (SHA-256):** `e002810893ff2583eacf75990a8069ca562c6584f0b9bd1fdef24e442e947229`
- **Governing Decisions & Plan Requirements:**
  - `docs/plan.md` lines 2220–2227: Multimodal file inputs — Intake on the chat route:
    - Structured content parts (`AudioPart`, `VideoPart`) joined with `ImagePart`.
    - Inline data URIs (`data:...;base64,...`) and raw base64 payloads accepted; remote URL fetching is off by default (`allow_remote_urls = false`).
    - Pre-decode bounds checking for images, audio, and video; payload size validated against byte bounds before base64 allocation/decoding (D-102).
    - Permissive bounds derived from available memory and remaining context tokens (`context_tokens - used_prompt_tokens`), with no arbitrary 4-image cap (D-102).
    - Audio longer than 30 seconds split into contiguous 30 s windows without refusal.
    - Video sampled at 2 fps with 256 tokens per frame.
    - Context token budget validation across prompt and all media items.

## Design & Implementation

1. **Structured Content Extension (`src/chat/chat.h`, `src/chat/chat.cc`):**
   - Added `AudioPart` (`media_type`, `source`, `format`) and `VideoPart` (`media_type`, `source`) to `src/chat/chat.h` and integrated into `MessagePart = std::variant<TextPart, ToolUsePart, ToolResultPart, ImagePart, AudioPart, VideoPart>`.
   - Updated `Content::PayloadBytes`, `Content::StorageBytes`, `Content::ProjectionBytes`, and `ProjectContent` in `src/chat/chat.cc`.
   - Non-text parts are rejected with clear, descriptive errors (`"image content requires a multimodal renderer"`, `"audio content requires a multimodal renderer"`, `"video content requires a multimodal renderer"`) when text-only templates are projected.

2. **Inline Data URI & Base64 Decoding (`src/chat/media_intake.{h,cc}`):**
   - Implemented `ParseMediaSource(source, fallback_media_type, max_bytes, allow_remote_urls)`:
     - Detects remote URL schemes (`http://`, `https://`, `ftp://`, `file://`, `ws://`, `wss://`) and refuses them by default (`"remote media URLs are not permitted (allow_remote_urls is false)"`).
     - Parses RFC 2397 `data:[<mediatype>][;base64],<data>` URIs and raw base64 payloads.
     - Computes decoded payload length `(valid_len / 4) * 3 - padding` *before* allocating output buffers or decoding base64 data, immediately refusing oversized inputs before decode.

3. **Layer-Compliant Pre-Decode Header Inspection:**
   - Adheres strictly to the architectural layer hierarchy (`chat` layer sits below `model`, verified by `tools/llmp_boundaries.py`): lightweight header inspectors are implemented directly within `src/chat/media_intake.cc` using only standard library headers.
   - **Image:** inspects PNG (IHDR), JPEG (SOF0..SOF15 markers), and WebP (VP8/VP8L/VP8X chunks in RIFF container) to extract width, height, and pixel counts.
   - **Audio:** inspects WAV RIFF/WAVE header and `fmt `/`data` chunks to extract sample rate, channels, bit depth, and duration.
   - **Video:** parses ISO Base Media File Format (MP4) box hierarchies (`moov` -> `mvhd` timescale/duration, `trak` -> `tkhd` width/height) to extract duration and video geometry.

4. **Media Intake Bounds & Context Token Budget (`DeriveMediaIntakeBounds`, `InspectAndValidateChatMedia`):**
   - `DeriveMediaIntakeBounds`: dynamically sets permissive default byte, pixel, duration, and frame bounds based on physical memory and remaining context tokens (`context_tokens - used_prompt_tokens`), avoiding artificial count limits.
   - `InspectAndValidateChatMedia`: iterates through all messages and media parts, decoding payloads under pre-decode bounds, extracting geometry, computing token costs (images: patch-merged grid tokens; audio: 750 tokens per 30 s window; video: 256 tokens per 2 fps sampled frame), and enforcing that `used_prompt_tokens + sum(media_tokens) <= context_tokens`.

## Verification & Test Results

The unit test suite in `tests/unit/chat_test.cc` validates the new media intake capabilities:
- `ChatContent.ProjectContentRefusesAudioAndVideoOnTextOnlyRenderer`: validates that `ProjectContent` rejects non-text parts with explicit multimodal renderer requirements.
- `MediaIntake.RefusesRemoteUrlsByDefaultForImageAudioAndVideo`: verifies rejection of `http://`, `https://`, `file://`, and `ftp://` URLs by default, both in `ParseMediaSource` and `InspectAndValidateChatMedia`.
- `MediaIntake.EnforcesByteBoundBeforeBase64Decode`: verifies that base64 payloads exceeding `max_bytes` are rejected before allocation/decoding.
- `MediaIntake.AcceptsMultipleImagesBeyondFourWhenContextAndMemoryPermit`: verifies that 6 images (exceeding legacy 4-image limits) are accepted when context and memory allow.
- `MediaIntake.SplitsLongAudioInto30SecondWindowsAndChecksContextBudget`: verifies that 65-second WAV audio is split into 3 contiguous 30-second windows (2250 estimated tokens) without refusal.
- `MediaIntake.InspectsMp4VideoHeaderAndSamples2FpsFrames`: verifies extraction of MP4 dimensions (640x480), duration (5.0s), 2 fps frame sampling (10 frames), and token estimation (2560 tokens).
- `MediaIntake.RefusesWhenAggregateMediaTokensExceedContextBudget`: verifies rejection when media tokens or prompt + media tokens exceed `context_tokens`.

### Execution Summary
```
[==========] Running 49 tests from 14 test suites ran. (1429 ms total)
[  PASSED  ] 49 tests.
boundary check: 767 files, 0 problem(s)
headers check: 0 problems
```
