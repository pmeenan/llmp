<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Messages Route and Claude Code Profile (`m35-messages-route`)

This experiment implements the Messages route and Claude Code client profile on the
runtime front door (`docs/plan.md` lines 1198–1248; `docs/client-api-baseline.md#messages`;
`docs/flare-assessment.md` §5):
1. **`POST /v1/messages` request parsing (`ParseMessagesRequest`)**:
   - `system` role handling: accepts string or array of text blocks, converted into leading
     `Role::kSystem` messages.
   - Claude Code attribution block stripping: standalone `x-anthropic-billing-header:` attribution
     blocks on block 0 of an array of text blocks are stripped so that shared-prefix caching excludes
     per-conversation fingerprinting; merged blocks or later entries are retained intact.
   - User and assistant messages: text and `tool_use` blocks (`id`, `name`, `input` JSON object);
     user `tool_result` blocks (`tool_use_id`, `content`, `is_error`) converted into `Role::kTool`
     messages. Unverified `thinking` / `redacted_thinking` blocks in assistant history are refused
     with a 400 error naming `"bound to a different conversation"`.
   - `tools` (`name`, `description`, `input_schema`) and `tool_choice` (`auto`, `none`, `any`, `tool`).
   - Claude Code default fields:
     - `thinking` (other than `{type: "disabled"}`) rejected with 400 naming `thinking`.
     - `context_management` accepted when only `clear_thinking_20251015` with `keep: "all"` or empty edits;
       others rejected with 400 naming `context_management`.
     - `output_config.effort` mapped onto `ChatRequest::reasoning_effort` and verified at render,
       rejecting unsupported effort with 400 naming `output_config`.
     - `cache_control` advisory markers accepted on system, messages, content blocks, and tools.
2. **Anthropic message responses, SSE streaming, and token counting**:
   - Non-streaming `MessageJson` and `MessageJsonBytes` producing the Anthropic message envelope
     (`content` array with `text` and `tool_use` blocks, `stop_reason` `end_turn` / `max_tokens` / `tool_use`,
     and truthful usage: `input_tokens = prompt_tokens - cached_tokens`, `cache_creation_input_tokens = 0`,
     `cache_read_input_tokens = cached_tokens`, `output_tokens = completion_tokens`).
   - Streaming on `POST /v1/messages` wired to `StreamEncoder(StreamRoute::kMessages)`: `message_start`,
     `content_block_start`, `text_delta`, `input_json_delta`, `content_block_stop`, `message_delta`,
     `message_stop`, and `: ping` keepalive.
   - `POST /v1/messages/count_tokens` counting tokens via `Backend::CountTokens` (host-only chat rendering
     and tokenization) without running decode or requiring GPU weight residency, returning `{"input_tokens": N}`.
   - `GET /v1/models` and `GET /v1/models/{id}` returning Anthropic model list and model shapes when
     `anthropic-version` or `x-api-key` is present, carrying `display_name` and `description`.
   - Protocol-shaped error responses (`{"type":"error","error":{"type":...,"message":...}}`) on `/v1/messages`
     and `/v1/messages/count_tokens`, including `Retry-After: 10` and `x-should-retry: true` on 429/503.

## Prospective Protocol

Prospective protocol `/tmp/protocol-m35-messages-route.md`
(SHA-256 `ea4e6615332ceab62d7181dd93f329855179d4954f9534797107fd1b807a00a9`)
governed the implementation and verification criteria.

## Verification

Unit tests in `tests/unit/api_test.cc`:
- `MessagesRequest.ParsesSimpleUserMessageAndOptions`: verifies model, max_tokens, temperature, top_p, top_k, stop_sequences.
- `MessagesRequest.HandlesSystemStringAndBlocksWithAttributionStripping`: verifies string system prompt, standalone attribution stripping on block 0, merged retention, and later-index retention.
- `MessagesRequest.ParsesToolsAndToolChoice`: verifies tools array, input_schema validation, and named tool_choice.
- `MessagesRequest.ParsesToolUseAndToolResultConversation`: verifies assistant tool_use and user tool_result conversion to `Role::kTool`.
- `MessagesRequest.RejectsAssistantThinkingBlocksWithBoundError`: verifies rejection with `"bound to a different conversation"`.
- `MessagesRequest.HandlesClaudeCodeDefaultFields`: verifies `{type: "disabled"}` thinking accepted, other thinking rejected naming `"thinking"`, valid context_management accepted, invalid context_management rejected naming `"context_management"`, output_config.effort mapped, and advisory cache_control.
- `MessagesRequest.EnforcesRoleSequenceAndLastMessage`: verifies trailing assistant rejected, user tool_use rejected, and `require_max_tokens=false` on count_tokens.
- `MessageJson.FormatsEnvelopeWithTruthfulUsageAndToolCalls`: verifies content array (text and tool_use), stop_reason, and truthful usage calculations.
- `AnthropicModelsJson.ShapesParseBack`: verifies model and models list shapes with display_name and description.
- `ServerTest.AnswersAnAnthropicMessage`: end-to-end HTTP `POST /v1/messages` non-streaming with `msg_` ID and Anthropic envelope.
- `ServerTest.StreamsAnAnthropicMessage`: end-to-end HTTP `POST /v1/messages` SSE streaming with `message_start` through `message_stop`.
- `ServerTest.CountsTokensOnMessagesRoute`: end-to-end HTTP `POST /v1/messages/count_tokens` returning `{"input_tokens": N}` with zero decode/chat calls.
- `ServerTest.ServesAnthropicModelsShapeWhenRequested`: `GET /v1/models` and `GET /v1/models/{id}` with `anthropic-version` and `x-api-key`.
- `ServerTest.AnthropicErrorsFormattedWithEnvelope`: verifies Anthropic error envelope and rejection of empty `anthropic-version`.
