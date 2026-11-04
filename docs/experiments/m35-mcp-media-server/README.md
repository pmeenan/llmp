<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Spike 46: Optional MCP Media Server (`m35-mcp-media-server`)

> **Status (slice 0h, 2026-11-03):** The server and its six tools exist (`src/cli/mcp_media.{h,cc}`, `tests/unit/mcp_media_test.cc`), but against a runtime only `generate_image` (no edits) can succeed; `generate_speech`, `transcribe_audio`, `generate_video` and `get_video_status` call routes that refuse with `400` until the pipelines exist.

## Protocol & Provenance
- **Governing Decisions & Plan Requirements:**
  - `docs/plan.md` lines 2345–2350: An optional MCP media server as a separate process calling the media routes, enabling coding agents whose built-in image generation cannot point at a local server to mix generated images into chat (Claude Code, OpenCode, Codex, Gemini CLI, Antigravity).
  - `docs/decisions.md`: D-005 (separate process outside hot path), D-046 (front-door and client vocabulary parity), D-101 (media pipelines), D-102 (bounded request memory and input validation).

## Design & Implementation

1. **CLI Wiring & Options (`src/cli/cli.cc`, `src/cli/mcp_media.{h,cc}`):**
   - Added `llmp mcp-media [--endpoint URL] [--api-key KEY]` command to `src/cli/cli.cc`.
   - Options:
     - `--endpoint URL`: URL to llmp inference runtime (default: `$LLMP_ENDPOINT` if set, else `"http://127.0.0.1:8080"`).
     - `--api-key KEY`: optional API key for Bearer authorization (default: `$LLMP_API_KEY`).
     - `--help` / `-h`: usage documentation.
   - Wired `mcp_media.cc` and `llmp_json` into `src/cli/CMakeLists.txt`.

2. **MCP JSON-RPC 2.0 Protocol Engine:**
   - Implemented `HandleMcpMediaMessage` and `RunMcpMedia` in `src/cli/mcp_media.cc`.
   - `initialize`: returns `protocolVersion` (echoing client version or `"2024-11-05"`), `capabilities.tools.listChanged: false`, and `serverInfo.name: "llmp-mcp-media"` with build version.
   - `notifications/initialized` and un-identified notifications: returns `std::nullopt` (no response emitted on stdout).
   - `ping`: returns empty result `{}` with matching `id`.
   - `tools/list`: returns JSON schema definitions for all 6 media tools.
   - `tools/call`: executes requested tool, handles missing/malformed arguments, translates responses into MCP content blocks, and handles errors with `isError: true`.
   - Error codes: `-32700` Parse error, `-32600` Invalid request, `-32601` Method not found, `-32602` Invalid params.

3. **Portable POSIX HTTP Transport (`DefaultHttpTransport`):**
   - Implemented standard POSIX socket client (`socket`, `connect`, `send`, `recv`, `close`, `getaddrinfo`).
   - Complies strictly with portability boundaries (`tools/llmp_boundaries.py`): no Linux-specific headers or flags (`SOCK_CLOEXEC`, `SOCK_NONBLOCK`, `MSG_NOSIGNAL`).
   - Parses HTTP status code and response headers, handling both `Content-Length` and connection-close payloads.
   - Supports pluggable `HttpPostFn` transport for deterministic dependency-injection in tests.

4. **MCP Media Tools Contract:**
   - `generate_image`: calls `POST /v1/images/generations`, formats text summary and `image` content block (`mimeType: "image/png"`).
   - `edit_image`: calls `POST /v1/images/edits`, formats text and edited `image` content block (`mimeType: "image/png"`).
   - `generate_speech`: calls `POST /v1/audio/speech`, encodes binary WAV bytes to base64, and returns `audio` content block (`mimeType: "audio/wav"`).
   - `transcribe_audio`: calls `POST /v1/audio/transcriptions`, returns `text` transcription content block.
   - `generate_video`: calls `POST /v1/videos`, returns video job status in `text` content block.
   - `get_video_status`: calls `GET /v1/videos/{id}` and if completed and `include_content: true` (default), fetches `GET /v1/videos/{id}/content`, encoding MP4 bytes into `resource` block (`mimeType: "video/mp4"`).

## Verification & Test Results

1. **Unit & Protocol Tests (`tests/unit/mcp_media_test.cc`):**
   - `McpMedia.InitializeAndPing`: verified `initialize`, `ping`, and notification suppression.
   - `McpMedia.ProtocolErrors`: verified JSON-RPC parse error, missing method, unknown method, and unknown tool error results.
   - `McpMedia.ToolsListCompleteness`: verified all 6 tools are advertised with valid schemas and required properties.
   - `McpMedia.ToolsCallWithCustomTransport`: verified all 6 media tools end-to-end against mock HTTP transport, including base64 media conversions and HTTP 4xx error propagation (`isError: true`).
   - `McpMedia.LiveLoopbackSocketTransport`: verified live POSIX socket connection against an in-process loopback TCP server on `127.0.0.1:0` using `DefaultHttpTransport` (validating request headers, bearer authorization, body framing, and response parsing).
   - `McpMedia.RunMcpMediaStdioLoop`: verified line-by-line stdio loop processing.
   - `Cli.McpMediaArgumentHandling`: verified `--help`, missing flag arguments, and unexpected argument handling in `llmp::cli::Run`.

2. **Test Runs:**
   - `mcp_media_test`: 7 / 7 passed.
   - `cli_test`: 19 / 19 passed.
   - `tools/llmp_headers.py`: passed.
   - `tools/llmp_boundaries.py`: 776 files, 0 problems.
   - `git diff --check`: 0 issues.
