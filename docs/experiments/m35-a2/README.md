<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Slice A2: Stricter Coding-Agent Acceptance

Aggregate evidence for M3.5 slice **A2** (`docs/plan.md`, `docs/foundry-local-assessment.md` §5):
exact-byte file edit preserving terminal LF (`0x0A`), real failing-tool recovery,
and zero invalid tool calls in the recorded HTTP/SSE stream.

## Defect found and fixed

Live testing with real **Claude Code 2.1.330** against `POST /v1/messages?beta=true`
exposed a bug in `chat::ProjectionStorageBytes` (`src/chat/chat.cc`):

- `src/runtime/service_request.cc` computes `conversation.max_projection_bytes =
  chat::ProjectionStorageBytes(conversation)` before setting
  `conversation.reasoning_effort` from `output_config.effort` (lines 379–385).
- `ProjectionStorageBytes` added `conversation.reasoning_effort->capacity()`
  unconditionally, charging 15 bytes of inline SSO storage on libstdc++ even though
  short effort strings (`"low"`, `"medium"`, `"high"`, `"xhigh"`, `"max"`) allocate
  zero heap bytes.
- Every Messages request with structured content and `output_config.effort` therefore
  failed at `chat::ProjectContent` with HTTP 400
  `"message projection exceeds its funded storage"` (`a2-claude-srv2`).
- Fix in `src/chat/chat.cc`: only add `reasoning_effort->capacity()` when
  `capacity() > std::string().capacity()` (heap-allocated). Covered by a regression
  check in `ToolCalls.A2FailingToolErrorPrefixAndRecoveryHistory`. (Follow-up note for
  `src/runtime/service_request.cc`, outside A2's touch scope: setting
  `conversation.reasoning_effort` before funding `ProjectionStorageBytes` would also
  cover any future heap-allocated effort string.)

## Harness and unit tests

- **`tools/clients/coding_agent_gate.py`**: reusable coding-agent acceptance harness
  with a streaming HTTP/SSE recording proxy (`RecordingProxy`) and strict transcript
  validator (`validate_transcript`) supporting Anthropic `/v1/messages` and OpenAI
  `/v1/chat/completions`, plus three drivers (`claude`, `messages`, `chat`). Enforces:
  1. Initial seeded unit tests genuinely fail.
  2. Real failing tool execution (`is_error: true` tool result) occurs and is recovered from.
  3. Repaired `clamp.py` matches expected bytes verbatim (`5dc84f69...`), including terminal LF.
  4. `test_clamp.py` remains byte-identical (`8c68a677...`).
  5. Independent `python3 -B -m unittest -q` passes after the agent completes.
  6. Recorded HTTP/SSE exchanges have zero HTTP errors, zero SSE errors, zero invalid
     or undeclared tool calls, and zero raw tool-call markup leaked into text.
- **`tools/tests/test_coding_agent_gate.py`**: 4/4 unit tests pass (undeclared tool
  name, malformed JSON arguments, raw markup leak, missing terminal LF rejection, and
  end-to-end mock `/v1/messages` failing-tool recovery).
- **`tests/unit/tool_calls_test.cc`**: added 3 A2 unit tests covering exact-byte
  edits with terminal LF across Qwen XML (including `RenderQwen38` round-trip and
  edge cases `""`, `"\n"`, `"a\n\n"`, `"a\r\n"`), Gemma object notation, and DSML;
  failing-tool `[tool error] ` normalization without duplication and SSO
  `reasoning_effort` projection funding; and explicit failure on malformed/unclosed
  calls in unforced `auto` mode.

## Live served-model acceptance runs (`spark-c4e2`)

Built `llmp-runtime` (`spark-native`) SHA-256 for `a2-claude-srv4`:
`a9b09c778d760767a9f51d2ae9ef4e501de742173c351dafbbf67b16a9557a3c` (note: `a2-live-gate`
ran on the pre-fix `chat.cc` binary before `a2-rebuild-test`, and `a2-claude-srv4` ran the
Claude Code client over an SSH tunnel from the workstation against the `a2-claude-srv4`
`spark-job` server).

Model: `qwen38-27b` (`ggml-org/Qwen3.8-27B-GGUF` Q4_K_M, published v1 artifact
`8578e3358f71ab77b6e885242970cfc8e822cf7a1910e0959e02948adefb4a3b`), context 16,384,
prefill chunk 512, 1 slot, `CUDA_DISABLE_PTX_JIT=1`, run under `spark-job --gpu-functional --owner a2 --mem 28G`.

| Cell | Job ID | Client / Route | Exchanges | Tool calls | Invalid calls / SSE errors / leaks | Error tool results recovered | Exact bytes + LF | Tests pass | Result |
| --- | --- | --- | ---: | ---: | --- | ---: | --- | --- | --- |
| `qwen38-27b` / `messages` | `a2-live-gate` | built-in strict loop (`POST /v1/messages`, SSE, T=0) | 4 | 5 | 0 / 0 / 0 | 1 | pass (`5dc84f69...`) | pass (`8c68a677...` untouched) | **PASS** |
| `qwen38-27b` / `chat` | `a2-live-gate` | built-in strict loop (`POST /v1/chat/completions`, SSE, T=0) | 4 | 5 | 0 / 0 / 0 | 1 | pass (`5dc84f69...`) | pass (`8c68a677...` untouched) | **PASS** |
| `qwen38-27b` / `claude` | `a2-claude-srv4` | **Claude Code 2.1.330** (`--bare --effort medium`, `CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096`, `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1`, `POST /v1/messages?beta=true`, SSE) | 5 | 6 | 0 / 0 / 0 | 1 | pass (`5dc84f69...`) | pass (`8c68a677...` untouched) | **PASS** |

Additional observation (`a2-live-gemma26`, `gemma26` `8e1aed2b63d8dde0a4ae9a8ccb4c911f702110d648bc7d254c1faf9c8ef905c8`,
context 8,192, built-in `messages` driver): 2 exchanges, 1 valid `run_tests` tool call
producing 1 error result, 0 invalid tool calls, 0 SSE errors, 0 markup leaks; the model
stopped after turn 2 with text instead of issuing `read_file`/`edit_file` (gate **FAIL**
on task completion, not on tool-call validity).

## Unit-test verification (`spark-c4e2`, `--shared --owner a2`)

- `tool_calls_test` (`a2-rebuild-test`): 64/64 passed (0 skipped).
- `tool_grammar_test` (`a2-rebuild-test`): 19/19 passed (0 skipped).
- `chat_test` (`a2-chat-api-tests2`): 53/53 passed (0 skipped).
- `api_test` (`ApiTools.*:MessagesRequest.*:MessageJson.*:AnthropicModelsJson.*:ServerTest.*`, `a2-chat-api-tests2`): 133/133 passed (0 skipped).
- Workstation checks: `python3 -m unittest -v tools/tests/test_coding_agent_gate.py` (4/4 passed),
  `python3 tools/llmp_boundaries.py` (923 files, 0 problems),
  `clang-format --dry-run --Werror src/chat/chat.cc tests/unit/tool_calls_test.cc` (clean).
