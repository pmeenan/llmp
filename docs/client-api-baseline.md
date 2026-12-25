<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Client API baseline

Documentation check: 2026-09-22. Decisions: D-040 (routes and client subset)
and D-045 (front-door listener, auth and CORS defaults, admission status and
keepalive contract, standard-client signals, alias echo), with D-047's
reasoning, storage and non-streaming corrections, following D-022/D-030.
This is the M5 implementation contract and test plan for the
inference front door, not a claim that llmpalooza serves these clients. M3
serves a minimal `/v1/chat/completions` and non-streaming raw
`/v1/completions` with supplied-token likelihoods on loopback and the tailnet
([runtime-serving.md](runtime-serving.md#the-chat-route), D-097), checked
with curl, not with these clients; the surface here arrives in M5 (D-087).
M3's route already does three things this document assigns to M5:
persistent HTTP/1.1 connections, SSE keepalive comment lines on Chat
Completions (below), and ignoring unknown fields by name under a
documented rule (the last section). Sources are live official documentation, not
pinned client binaries; recheck and record exact client versions and
configurations when running acceptance.

D-100 adds the bounded [literal likelihood contract](runtime-serving.md#literal-completions-and-likelihoods):
OpenAI echo/logprobs and vLLM prompt_logprobs, including max_tokens zero.
Chat Completions takes OpenAI's `logprobs: true` with `top_logprobs` 0 to 20
(T6a-4): `choices[].logprobs.content[]` of `token`, `logprob`, `bytes` and
`top_logprobs`, in the JSON body and in each streamed content delta, scored by
the same device record; with `tools`, or on a channel-format model, it is a 400
([chat logprobs](runtime-serving.md#chat-logprobs)).
This does not claim full client acceptance. The initial one-row scorer is
memory bounded and has decode-like throughput; generation quality suites
still need ordinary long prefill to exercise large attention tiles.

Related assessments: the [Ollama and API capability assessment](api-capabilities.md)
(D-041/D-042: Ollama subset, discovery, continuation close, download/warm jobs,
file modalities, MCP management, sharing controls, embeddings), the
[vLLM API gap assessment](vllm-api-assessment.md) (D-043/D-044: direct
compatibility, tokenization/rendering, constrained output, reasoning,
reranking, metrics, raw Completions) and the
[OpenRouter assessment](openrouter-api-assessment.md) (D-046: model-metadata,
reasoning and hint spellings adopted on the OpenAI-shaped routes; hosted-routing
features excluded). Delivery milestones for scope outside M5 are in
[plan.md's milestone ladder](plan.md#milestone-ladder). D-040's JSON response
envelopes do not imply schema-constrained generation; that comes from D-043.
Advertise only the implemented feature profile; llmpalooza extensions stay separate.

## Scheduling and media detail

Chat Completions and Responses accept these `service_tier` values. Other
values return HTTP 400. The response object and each Chat chunk report
the effective class, including when the operator caps a model to background.

| Requested | Local class | Reported |
| --- | --- | --- |
| `priority`, `scale` | Priority | `priority` |
| omitted, `null`, `auto`, `default` | Interactive | `default` |
| `flex`, or any tier capped to background | Background | `flex` |

Only `WS /v1/realtime` gets the internal Realtime class. Its transcription,
chat and speech turns precede HTTP priority work even on a background-capped
model. Held continuations and starvation protection still apply. Sending
`"service_tier":"realtime"` over HTTP returns 400. The server favors keeping
the session's models resident while connected, subject to memory pressure.

User image and video parts accept `detail` on the part or inside the URL
object, including with `file_id`. Chat uses `image_url` and `video_url`.
Responses uses `input_image` and `input_video`. Values are `auto` (the default for omitted or null detail),
`high` and `low`. Invalid values return 400. Low detail allows reduced JPEG
decoding and reduces the pixel budget on dynamic encoders. Rate-based video
sampling also halves its target FPS. Scheduling leaves media detail,
precision and thinking settings unchanged.

## Named clients

| Client | Documented connection and selected baseline | Evidence limits |
| --- | --- | --- |
| OpenCode | Custom provider with `/v1` base URL and configured model IDs; select Chat Completions. The main docs use `provider`, `npm: @ai-sdk/openai-compatible`, and `options.baseURL`; they explicitly distinguish `/v1/chat/completions` from `/v1/responses` via `@ai-sdk/openai`. Model limits and capabilities come from models.dev or the user's `models` config, not from `/v1/models`. | The separately published v2 docs use different configuration/package names. Pin the installed version and follow its matching docs; do not combine schemas. |
| Codex | Custom provider with `base_url`, `env_key`, and `wire_api = "responses"`; serve `POST /v1/responses` over HTTP/SSE. The config reference documents `responses` as the only `wire_api` value and the default. Documented defaults: `stream_idle_timeout_ms` 300000, `request_max_retries` 4, `stream_max_retries` 5. `ollama` and `lmstudio` are reserved built-in provider IDs; Ollama's Codex guide configures `http://localhost:11434/v1/` with Responses, and `codex --oss` selects a local provider. | Validate the chosen CLI build first; desktop/IDE compatibility is not established. With response storage disabled, Codex returns `reasoning` items, including `encrypted_content`, on later turns; the profile must accept items llmpalooza produced. Whether the built-in `ollama` provider can target another host, and exactly what it sends, is unverified. |
| Claude Code | `ANTHROPIC_BASE_URL` selects Messages; serve `POST /v1/messages`, including `?beta=true`, and `POST /v1/messages/count_tokens`. With `CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1` it also calls `GET /v1/models?limit=1000` in the Anthropic list shape with a 3 s default timeout, treats any redirect as failure, and keeps entries whose `id` contains `claude` or `anthropic`. `x-claude-code-session-id` and, on subagent traffic, `x-claude-code-agent-id` arrive on every request. The gateway hint headers are off by default on a custom base URL and arrive only with `CLAUDE_CODE_GATEWAY_HINT_HEADERS=1` (v2.1.273+): then every request carries `x-claude-code-request-class` (`main`, `subagent`, `workflow`, `compaction`, `auxiliary`) and the first main-conversation request after a compaction carries `x-claude-code-context-compacted`. Startup may also send a best-effort `HEAD /api/hello` probe that can be rejected. | Use a gateway credential, configured local model IDs and supported capabilities. Unrecognized aliases receive the full current-model field set: adaptive `thinking`, `output_config` effort and `context_management` with its beta header, plus `cache_control` markers and a conversation-fingerprinted attribution block as the first `system` entry. Claude Code aborts a stream silent for 300 s, reads integer `retry-after` and stops retrying above 60 s, reads `x-should-retry`, and matches error wording to recover from capability rejections. Background requests use the main model unless `ANTHROPIC_DEFAULT_HAIKU_MODEL` pins one, except that a credential supplied through `ANTHROPIC_API_KEY` with `ANTHROPIC_AUTH_TOKEN` unset can send them to the default Haiku ID; the pinned profile uses `ANTHROPIC_AUTH_TOKEN` or pins the Haiku variable. |
| Cursor | Target the OpenAI-compatible chat path, pending an actual custom-endpoint capture. | Official BYOK docs cover chat models, exclude Tab, and say requests pass through Cursor servers. They do not specify a complete custom-endpoint wire contract. Arbitrary local-model Agent compatibility remains unverified. |

Sources: [OpenCode providers](https://opencode.ai/docs/providers/),
[OpenCode v2 providers](https://opencode.ai/v2/docs/providers),
[Codex configuration](https://learn.chatgpt.com/docs/config-file/config-reference),
[Codex custom providers](https://learn.chatgpt.com/docs/config-file/config-advanced),
[Ollama's Codex guide](https://docs.ollama.com/integrations/codex),
[Claude Code connection](https://code.claude.com/docs/en/llm-gateway-connect),
[Claude Code gateway protocol](https://code.claude.com/docs/en/llm-gateway-protocol),
[Cursor BYOK](https://cursor.com/help/models-and-usage/api-keys).

Cursor's server-mediated path implies that a workstation loopback address is
not a sufficient deployment route. Keep D-014's local default; any reachable
remote deployment requires explicit configuration and protected transport,
with authentication optional there too (D-014's owner note, 2026-09-28).
This check does not authorize publishing a server or sending prompts to
Cursor. Cursor remains a named target with an M5 validation gap, not a
reason to claim all four clients already work.

## M5 surface

All routes terminate at the single inference front door (D-045 defines its
listener, authentication and CORS defaults). This is a bounded compatibility
subset, not a clone of either hosted platform. The following choices are
llmpalooza requirements informed by the linked protocol references.

| Route | Baseline behavior |
| --- | --- |
| `GET /` / `HEAD /` | Added in M3.11 Wave 5: unauthenticated content-negotiated root discovery (`?format=json\|html\|markdown\|md\|text\|plain` or HTTP `Accept`: defaults to `text/markdown`, also supports `application/json` and `text/html`). Reports version, `base_url`, `auth_required`, `default_model`, `installed_models_count`, and links to all discovery and inference routes. |
| `GET /llms.txt` / `HEAD /llms.txt` | Added in M3.11 Wave 5: unauthenticated Markdown agent root index pointing to `/v1/models`, `/llmp/v1/models`, `/llmp/v1/catalog`, `/llmp/v1/archive`, `/llmp/v1/openapi.json`, `/llmp/v1/skill.md`, and `/.well-known/mcp/server-card.json`. |
| `GET /llmp/v1/openapi.json` | Added in M3.11 Wave 5: unauthenticated OpenAPI 3.1.0 specification covering all HTTP routes, payloads, and `"model": "default"` semantics. |
| `GET /llmp/v1/models`, `GET /llmp/v1/models/{id}` | Added in M3.11 Wave 5 (optional-auth): active + imported model inventory across the configured store (distinct from OpenAI-compatible `GET /v1/models`). |
| `GET /llmp/v1/catalog`, `GET /llmp/v1/catalog/{id}` | Added in M3.11 Wave 5 (optional-auth): curated qualified model catalog cross-referenced against installed models and the local checkpoint archive (`huggingface_url`, `installed`, `archived`). |
| `GET /llmp/v1/archive`, `GET /llmp/v1/archive/{repo...}` | Added in M3.11 Wave 5 (optional-auth): checkpoint archive discovery (returns `200 OK` with `"available":false` when unset or unmounted). |
| `GET /v1/models`, `GET /v1/models/{id}` | List of configured, supported model IDs, including unloaded models, in the OpenAI shape by default and in the Anthropic list shape (from M3.5, with Messages, [plan](plan.md)) when the request carries `anthropic-version` or `x-api-key`. Claude Code's opt-in discovery sends `x-api-key` only when an API key or helper is configured and a bare bearer `Authorization` otherwise; both shapes carry `data[].id`, `display_name` and `description`, which is all Claude Code reads, so a missed discriminator cannot break discovery. Answered from the catalog with no I/O and no redirect, inside Claude Code's 3 s bound. Entries carry `display_name` and `description` naming the actual model behind an alias. Listing does not load weights or promise admission. Entries carry the D-046 OpenRouter metadata fields (`context_length`, `architecture`, `top_provider.max_completion_tokens`, `supported_parameters`, `default_parameters`, `per_request_limits`, `hugging_face_id`) plus M3.11 Wave 5 enrichments (`default`, `aliases`, `format`, `max_slots`, `capabilities` with `modalities`/`streaming`/`tools`/`reasoning`/`json_schema`/`vision`/`audio`/`fim`/`decision_layouts`/`endpoints`, `source_repo`, and `huggingface_url`) with values from the artifact, configured limits and the implemented profile only; pricing and uptime are omitted. Passing `"model": "default"` (or omitting `model`) on inference routes resolves to `client.default_model`, or falls back to the first compatible installed model, subject to the [retrieval and moderation rules](#retrieval-and-moderation-m41-b2). |
| `POST /v1/chat/completions` | Text conversations, `file` parts with inline `file_data` or a local `file_id` in user messages: plain text (DocIn-1) or a PDF read page by page from its text layer (DocIn-2b; encrypted PDFs and image-only PDFs on a model without images refuse with `400`) and, for a model that takes images, each page also drawn as an image after its text (DocIn-2c), function tools and tool results (on M3's chat route from M3.5, [plan](plan.md); M5 re-verifies them in acceptance case 2), JSON responses and SSE streaming. Image, audio and video content parts arrive on M3's chat route in M3.5 (D-101) and carry over. |
| `WS /v1/realtime?model=<chat-model>` | Stateful Realtime JSON events, manual or server VAD turns, tool calls and optional composed audio. |
| `POST /v1/responses` | Text input/history, instructions, function calls/results, JSON responses and SSE streaming; stateless full-history operation. `input_image` parts for models validated for images (D-101). |
| `POST /v1/messages` | On the runtime from M3.5 with the Claude Code profile ([plan](plan.md)); M5 re-verifies it. Messages accepts text and system blocks, tools and results, JSON responses and SSE streaming. Plain-text `document` blocks use `text`, `base64` or `content` sources (DocIn-1). A `base64` PDF yields one framed document per page (DocIn-2b), including the page image for vision models (DocIn-2c). Local `file` sources accept a `file_id` for documents and images. Encrypted PDFs, image-only PDFs on models without vision and `url` sources return 400. Honor supported version semantics and handle the beta query independently of routing. `image` blocks for models validated for images (D-101). |
| `POST /tokenize`, `POST /detokenize` | Inspect chat or literal prompts and decode token IDs using the selected model. |
| `POST /v1/messages/count_tokens` | From M3.5, with Messages. Count supported input using the selected model's actual tokenizer and prompt rendering, including system/tool overhead. No decode or weight residency is needed. Counts describe the local model, not Claude tokenization. |
| Gemini API: `GET /v1beta/models`, `POST /v1beta/models/{model}:generateContent`, `:streamGenerateContent?alt=sse`, `:countTokens` | Added by D-101 for Gemini CLI and the google-genai SDKs. Text and tool turns, image `inlineData` in and out. Gemini CLI requires HTTPS off loopback. |
| Fill-in-the-middle: `suffix` on `POST /v1/completions`, `POST /v1/fim/completions`, `POST /infill` | Added by D-101 for code-completion clients (Continue, Tabby, Twinny, llama.vscode, Zed). Only on models whose tokenizers carry FIM tokens; others refuse explicitly. |
| Remote MCP (`GET`/`POST`/`DELETE /mcp`) & `GET /.well-known/mcp/server-card.json` | Added in M3.11 (D-152): separate-process Streamable HTTP MCP adapter (`llmp-mcp`, D-005) behind the front-door `/mcp` reverse proxy (strips client-supplied `X-Llmp-Auth-Scope` and injects verified `anonymous`/`inference`/`admin` scope). Exposes live-capability `initialize` instructions, `llmp://models`, `llmp://status`, and `llmp://guide` resources, 21 default tools (`list_models`, `get_model_info`, `list_archive`, `get_archive_info`, `list_media_models`, `ask_model`, `generate_image`, `edit_image`, `generate_speech`, `transcribe_audio`, `generate_video`, `get_video_status`, `cancel_video`, `decide`, `embed`, `get_artifact`, `warm_model`, `release_model`, `close_continuation`, `install_model`, `import_status`) plus admin-only `remove_model` when `X-Llmp-Auth-Scope: admin`. Also available locally over stdio via `llmp mcp`. Server card advertises `protocolVersion: "2025-11-25"`, `streamable-http` transport, auth schemes, and capabilities. |
| `GET /llmp/v1/skill.md` (alias `/.well-known/llmp-skill.md`) | Added in M3.11 (D-152): serves a live-configured `SKILL.md` (YAML frontmatter + concise `curl` recipes for `/v1/*` and `/llmp/v1/*`, pre-filled with the request's base URL and `$LLMP_API_KEY` env-var placeholder — never raw secrets) for zero-MCP agent integration. |
| `GET /llmp/v1/client-config?client=<name>` | Added in M3.11 (D-152): returns ready-to-run CLI commands and config snippets (`opencode`, `claude-code`, `codex`, `gemini`, `antigravity`, `cursor`, `openai`, `ollama`, `env`, `pi`, `hermes`) without embedding raw secrets. |

Token counting follows the [Messages count contract](https://platform.claude.com/docs/en/api/messages/count_tokens).
Its inclusion is our usability choice; Claude Code can estimate when absent.
Unknown model IDs fail explicitly; never silently map a Claude/OpenAI name to a
different model. Owner-configured aliases identify their actual model, and the
response echoes the requested alias while the resolved artifact identity
travels in an extension header (D-045).

### Client-aware `/v1/models` discovery (M3.11, D-152)

- **Claude Code `claude-local-<id>` aliasing:** When `GET /v1/models` detects
  Claude Code (`User-Agent: claude-cli/...`, `x-app: cli`, or
  `x-claude-code-session-id` with `anthropic-version`), non-chat models are
  omitted and chat models whose IDs lack `claude` or `anthropic` are exposed
  under truthful `claude-local-<id>` aliases (never hijacking real Anthropic
  model names per D-045). Requests referencing `claude-local-<id>` resolve back
  to the real `<id>` (`ResolveClaudeLocalAlias`).
- **OpenCode chat-only `/v1/models` filtering:** When `GET /v1/models` detects
  OpenCode (`User-Agent`, `X-Title`, `Referer`, or `HTTP-Referer` containing
  `opencode`), or receives `X-Llmp-Models-Filter: chat` or `?filter=chat`,
  non-chat models (image, video, speech, transcription, embedding, rerank, moderation, decision)
  are omitted so chat pickers stay clean while the full catalog remains
  available via unfiltered `/v1/models` and `/mcp` (`list_models`,
  `llmp://models`). Generated `opencode.jsonc` snippets send `"X-Title": "opencode"`
  and can add `"X-Llmp-Models-Filter": "chat"` for generic fetch user agents;
  OpenCode's `experimental.image_generate` integration targets
  `POST /v1/images/generations` (live client verification tracked in M3.11
  Step 7).

### Prompt inspection and assistant continuation

`POST /tokenize` takes a model and either a string `prompt` or Chat Completions
`messages`. It returns the prompt bytes as a JSON string, `tokens`, `count`,
`max_model_len` and `tokenizer` metadata (vocabulary size, BOS and EOS IDs,
and BOS policy). Literal prompts use Completions encoding. Chat prompts use
the inference renderer, including its marked control tokens and media fits.
`add_special_tokens` defaults to true for literal prompts and false for chat.
When enabled it applies the tokenizer's automatic BOS policy once.
`POST /detokenize` takes `tokens` and returns `prompt`, including control
tokens. Tokenizer normalization can change the original spelling.

Chat Completions and Messages continue a final assistant text prefix on
native Qwen 3.8 and Gemma 3/4 templates. The renderer preserves whitespace
and leaves the turn open. Clients receive only the generated continuation.
Qwen renders the prefix after a closed thinking block (empty when no
reasoning is supplied), so generation continues in answer text. Chat
Completions accepts explicit `continue_final_message` and
`add_generation_prompt` only when they agree with the final role.
Continuation with structured output or grammar constraints returns 400,
as do templates without an open-turn renderer, including interpreter fallbacks.

### Chat Completions

Chat Completions and Responses accept `presence_penalty` and `frequency_penalty`
in [−2, 2], positive `repetition_penalty` (default 1), and `logit_bias` with up
to 65,536 distinct decimal vocabulary IDs and values in [−100, 100]. Creative
controls include `typical_p` in (0, 1] and nonnegative `dry_multiplier`
(defaults 1 and 0). See [sampling](tokenizer.md#sampling) for ordering.

Both routes accept one of `structured_outputs.regex` (full match, 4 KiB),
`choice` (1–8,192 literal strings), or `grammar` (GBNF with a `root` rule,
allowing continuation after `::=`, after `|` and within groups). Responses
also accepts these as `text.format.type` with a same-named value. Both syntaxes
support character classes, groups, alternation and repetition. Regex supports
outer anchors and `\d`, `\s`, `\w` and their complements. Unsupported constructs,
including lookaround, return 400.
Group and rule depth are bounded at 32. The parser charges up to 1,024
expanded terms including repetition and rule inlining, except for flat
literal choices. GBNF allows 256 KiB, 256 rules and 64 variable quantifiers.

Preserve system/developer/user roles, ordered history, tool-call IDs and
tool-result links. Keep system instructions separate through normalization and
model-template rendering; include role/template identity in cache matching.
Return indexed `choices`, assistant content or `tool_calls`, appropriate
`finish_reason` and truthful usage. Streaming uses `chat.completion.chunk`
objects with deltas, indexed tool-call argument fragments, a finishing chunk,
optional requested usage and the `[DONE]` terminator. Send the first chunk
with the assistant role delta as soon as the request is admitted, and SSE
comment lines as keepalives while weights load or prefill runs (D-045). After
headers, a failure is a data event carrying an `error` object followed by
termination without `[DONE]`. A partial argument fragment is not yet a
complete JSON object. Implement and test the selected model's tool template;
an HTTP-shaped response alone does not prove tool use. Reasoning output on
this route uses `reasoning` for both current vLLM and OpenRouter; only a
pinned legacy profile may use `reasoning_content`. OpenRouter also uses
`reasoning_details`, with llmpalooza-signed blocks carrying `format: "unknown"`
and llmpalooza identity/version inside their opaque signatures (D-047). The
version is that of the signature's representation, an integer independent
of the product version (D-062; version 1, `src/base/surface_versions.h`),
whose contents M5 fixes. A signature of a version the runtime does not
implement is one it cannot verify. D-043
owns the contract; D-046 adds the `reasoning` request object and
`cached_tokens`/`cache_write_tokens` usage reporting. OpenRouter's
`transforms`, `plugins` and routing suffixes are rejected explicitly, never
ignored (D-046).
`chat_template_kwargs` (vLLM's extension, e.g. `{"enable_thinking": false}`) is
accepted on this route: an object whose entries set the template's own
variables. Every name must be a top-level variable the model's chat template
reads, else the request is a 400 naming it, never silently ignored; the
options the runtime types (`enable_thinking`, `thinking`, `preserve_thinking`
booleans, `reasoning_effort` one of none, minimal, low, medium, high, xhigh,
max that the template distinguishes) are type-checked at parse, and the names
the request owns (`messages`, `tools`, `documents`, `add_generation_prompt`,
`bos_token`, `eos_token`) are refused. Any other name (Muse's
`reasoning_strength`, `knowledge_cutoff`, `current_date`,
`tool_namespace_descriptions`) takes the JSON value as sent. A model's
`[models.<name>] chat_template_kwargs` setting supplies defaults the request's
entries override by name; the literal completions route refuses the field.
See the [Chat Completions reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create).

### Responses

A `function_call_output.output` array accepts `input_text` and `input_image`.
Images follow the group of parallel tool results in order. They use the
same inline image validation, `detail`, context fitting and replay keys as
user images. Remote URLs and images on text-only models are refused.

Keep output item IDs distinct from `call_id`; associate each
`function_call_output` with its call. Support function definitions and choices
used by the pinned client profile, including multiple calls and result turns.
Custom/free-form tools are separate protocol types: either implement the
profile's types or configure a verified function-only profile; do not relabel
or silently drop them. See [function calling](https://developers.openai.com/api/docs/guides/function-calling).

For SSE streaming requests, emit typed lifecycle events (`response.created`, `response.in_progress`)
immediately on admission, ordered output-item/content-part events, text or
function-argument delta/done events, and the appropriate completed/incomplete/
failed terminal response with usage. SSE comment lines serve as keepalives
between lifecycle and delta events (D-045). Do not translate Chat Completions
by merely changing the URL, or signal Responses completion with `[DONE]`
alone. See [streaming Responses](https://developers.openai.com/api/docs/guides/streaming-responses).

Statelessness (D-047): accept `store: false`; omission means false in this
profile. Reject explicit `store: true`, non-boolean values, non-null
`previous_response_id` and conversation references with a protocol-shaped
400 before admission. Nothing is retrievable afterwards. Accept `reasoning` input items that llmpalooza produced, or
empty ones, on later turns; encrypted reasoning continuity, if ever offered,
uses llmpalooza's own opaque blobs and never a provider-shaped imitation.
`prompt_cache_key` is an advisory retention hint (D-045). M5 does not promise
hosted tools, background jobs, stored-response retrieval or remote compaction.
Reject unsupported semantic requests explicitly. In particular, if
a pinned Codex build requires compaction or a tool variant that cannot be
disabled through supported configuration, that profile fails compatibility
until implemented or D-040 is amended. Stateless wire operation still permits
bounded internal prefix/continuation reuse (D-031).

M4.1 also accepts a WebSocket upgrade at `GET /v1/responses`. Send one
masked text message with `type: "response.create"` and the ordinary request
fields per turn. Each Responses event is one JSON text frame. Wait for the
terminal event before sending the next turn and supply full history each
time. The HTTP body limit applies across fragments. Closing cancels active work.
An idle socket gets a Ping halfway through the idle timeout. A Pong or other
traffic renews the timeout. Idle expiry, eviction and drain send Close 1001.

On `GET /v1/realtime?model=<chat-model>` the same upgrade and browser
checks apply. Use Bearer auth or offer `realtime` and
`openai-insecure-api-key.<key>` as subprotocols. Only `realtime` is echoed.
By default, deltas and completions use the GA names
`response.output_text.delta` / `.done`, `response.output_audio.delta` / `.done`
and `response.output_audio_transcript.delta` / `.done`. Offering
`openai-beta.realtime-v1` selects `response.text`, `response.audio` and
`response.audio_transcript` with the same suffixes. Both modes emit
`conversation.item.created` and `response.content_part.added` / `.done`.
The server sends `session.created`. Use `session.update` to select text
or audio, instructions, voice, function tools and sampling settings.
Output and default input are mono 24 kHz PCM16. Set `input_audio_format` to
`wav` or, with the media module, `mp3`, `opus`, `ogg`, `flac`, `aac` or `m4a`
to append pieces of one complete file per commit (clear or commit before
changing the format). Manual turns (`turn_detection: null`) are the default.
To enable automatic turns (requires `input_audio_format: "pcm16"`), set
`LLMP_VAD_MODEL` before starting the server (or set `ServerOptions::vad_model`
when embedding it) to the
[pinned Silero ONNX file](licensing.md#silero-vad-v512). With no explicit
path the server looks for `silero_vad.onnx` at the root of the installed
model store. A transcription
model is also required. Request detection in a session update, for example

```json
{"type":"session.update","session":{"turn_detection":{"type":"server_vad","threshold":0.5,"prefix_padding_ms":300,"silence_duration_ms":500,"create_response":true,"interrupt_response":true}}}
```

The example shows the defaults. Missing or invalid weights give
`vad_model_unavailable`. Detection runs on 32 ms frames. The start time
includes available pre-roll and the stop time includes trailing silence,
both measured from the beginning of incoming audio. The two
`input_audio_buffer.speech_started` and `input_audio_buffer.speech_stopped`
events identify the same item as the automatic commit. Set
`interrupt_response` to false to let an active response finish, or
`create_response` to false for transcription without automatic generation.
A partial turn detection update preserves omitted settings. Pre-roll must
leave room for a 32 ms frame. Continuous speech commits before the next
frame would exceed the buffer limit. New speech also supersedes pending
automatic replies when interruption is enabled. Clearing the buffer drops
uncommitted segments and resets detection while preserving the audio clock.

For manual turns, use the following sequence.
Add text or function results with `conversation.item.create`. For speech,
append base64 chunks with `input_audio_buffer.append` (at most 16 MiB
decoded in total, also bounded by the body and request memory limits).
Clear or commit the buffer. One `response.create` may follow a commit immediately.
It runs after `conversation.item.input_audio_transcription.completed`.
The server uses the first transcription model and the first 24 kHz speech
model with named voices. Its first voice is the default. Other registrations
start in text mode when no compatible voice is available.
Speech synthesis starts after text generation and returns PCM in chunks.
Without the corresponding backend the socket reports
`audio_transcription_unavailable` or `audio_output_unavailable`.
A second create during generation gets an error. `response.cancel` interrupts
the active turn and leaves the connection available after `response.done`.
Cancellation keeps partial assistant text. Items added during a turn follow
it in history. Use `conversation.item.delete` to remove an item or
`conversation.item.truncate` with `content_index: 0` and `audio_end_ms` to
shorten assistant audio. Truncation clears its transcript because the
synthesizer supplies no word timings. History lasts until disconnect.

Ollama `POST /api/chat` and `POST /api/generate` stream NDJSON by default.
Use `stream: false` for one JSON object. Both accept sampling `options`,
`format` and base64 images on vision models. Chat accepts tools. Generate
wraps the prompt and optional system message unless `raw: true` requests a
literal text completion. With no `num_predict`, or with -1 or -2, generation
can fill the remaining context. Literal mode rejects nonempty images and
system messages, structured output, thinking controls and active penalty
modifiers. Templated requests support boolean `think` and effort strings.
Sampling options include `min_p`, `typical_p`, `repeat_penalty`, presence
and frequency penalties. Unsupported fields such as `suffix`, `template`,
`logprobs`, `num_ctx` and mirostat controls get HTTP 400.

`POST /api/embed` accepts one input string or an array. It rejects
`truncate: false` and nonempty options. Final generation records report
nanoseconds for total wall time, paging, compute through the first token
and later compute. Embeddings report total and paging time.

`GET /api/ps` lists active models. The driver samples resident weight bytes
(`size_vram`) from the catalog on demand. `size` is artifact weight bytes.
The advisory `expires_at` is null without a current hint. Expiry and loss
of residency clear it. See the D-045 advisory signals below.

#### Realtime VAD numerical check (2026-12-25)

The x86-64 CPU build compared every 16 kHz frame against the pinned
v5.1.2 Python `OnnxWrapper` with ONNX Runtime 1.32.0 (CPU, one thread).
[Silero's English recording](https://models.silero.ai/vad_models/en.wav)
(SHA-256 `89f17d9c94c4b31eb320f424628bcbc920abaddbee6e2760fd868bfb1d9a2e47`)
gave maximum absolute probability error 2.44379e-6 over 1,923 frames.
The [lights fixture](experiments/m35-p4-audio/inputs/lights.wav)
gave 5.66244e-7 over 167 frames. Both use signed PCM16 divided by 32768,
16 leading silent frames, zero padding to a multiple of 512 samples,
then 32 trailing silent frames. Reset state once per file. The gate is
strictly below 1e-4. Run `silero_vad_test` with `LLMP_VAD_MODEL` set
for the built-in lights comparison. To repeat the recording check, set
`LLMP_VAD_REFERENCE` to a file containing consecutive little-endian float32
records of 512 normalized samples followed by the wrapper's probability.
This comparison isolates network inference. The WebSocket tests use
24 kHz PCM16 through the streaming resampler.

### Messages

Keep top-level system content separate from message roles. Preserve ordered
text and `tool_use` blocks and user `tool_result` blocks linked through
`tool_use_id`; return correct stop reasons such as `end_turn`, `tool_use` and
`max_tokens`, and truthful usage. See the
[Messages reference](https://platform.claude.com/docs/en/api/messages/create).

SSE uses `message_start`, indexed content-block start/delta/stop events,
`message_delta`, and `message_stop`. Send `message_start` as soon as the
request is admitted, since its input count needs only the tokenizer, then
`ping` events during long silent intervals including model switches (D-045);
support in-stream errors and never disguise an error as successful completion.
Tool inputs stream as `input_json_delta` fragments. See
[Messages streaming](https://platform.claude.com/docs/en/build-with-claude/streaming).

Accept configured gateway credentials through bearer or `x-api-key` auth;
validate `anthropic-version`. Bound headers, including comma-separated beta
values. Llmpalooza terminates inference rather than forwarding to Claude: it must
implement, explicitly reject, or document safe advisory handling for each
profile's beta/body feature. Disable unsupported client features through
documented settings and verify the actual requests. Pin main and auxiliary
model choices and real context limits in that profile.

Fields Claude Code sends by default to an unrecognized alias, and their
handling:

- `thinking` with `type: adaptive`: honor on models whose reasoning contract
  (D-043) supports it; otherwise reject with a 400 that names the `thinking`
  field, which the client documents as its trigger to disable thinking for
  the conversation. Llmpalooza signs its own thinking blocks; a block it cannot
  verify is rejected with the documented `bound to a different conversation`
  wording so the client drops earlier thinking blocks and retries. Never
  fabricate a provider's signature or accept one blindly.
- `context_management` and its beta header, and beta tool-schema fields: the
  client does not retry these rejections, so the profile's default
  configuration must either implement the requested strategy or document
  `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1` as part of the pinned setup.
- `output_config` effort and structured output: honor where the model and
  D-043 contracts support it; otherwise reject naming the field.
- Context exhaustion: a 400 in the documented prompt-too-long form, or one
  carrying the gateway doc's stable `capability_rejected:` token, so the
  client's reactive compaction runs instead of a dead end.
- `cache_control` markers: advisory retention hints, never identity or a
  retention grant (D-045); usage reports real cache reads only, and writes
  as tokens submitted for retention (D-055).
- The attribution block: stripped when it arrives unchanged as the first
  `system` entry, matching the behavior the client documents for the
  first-party endpoint, so shared-prefix identity excludes its per-conversation
  fingerprint (D-045). Only an entry consisting solely of the block is
  stripped; an entry that merges it with other text is left intact so no
  user system content is dropped. Its contents are never logged.
- `x-claude-code-request-class` and `x-claude-code-context-compacted`:
  scheduling and release signals under D-045, present only when the pinned
  profile sets `CLAUDE_CODE_GATEWAY_HINT_HEADERS=1`; absence means default
  policy. The compaction request itself is interactive work.
- Background and auxiliary requests: alias them to the main model by default;
  a different model turns every side request into a switch. The profile
  records the choice and acceptance counts switches caused by side requests.

Error bodies are part of this contract: the client matches wording to decide
whether to retry and what to disable, so keep the protocol's error shape and
the documented phrases, and set `retry-after` and `x-should-retry` per D-045.

## Front door, timing and admission (D-045)

**Listeners, auth and CORS.** One inference front door per conductor serves
`/v1/*`, the Ollama `/api/*` profile and read-only discovery on one
configurable port; management is a separate listener, local-only by default
(D-014). A loopback-bound front door accepts requests without a credential
until an inference credential is configured, because Ollama-native clients
send none, and while anonymous access is on a presented credential is ignored
rather than checked, because OpenAI SDK clients send a placeholder. No
binding requires a credential (D-014's owner note, 2026-09-28, amending
D-045): an inference credential is an optional feature, as llama-server's
and vLLM's API keys are, never a precondition for a binding. Once a
credential is required, a request carrying both `Authorization` and
`x-api-key` must validate on each. Authorization is decided per operation,
never by path prefix, and an inference credential never carries management
authority. Cross-origin requests are allowed from loopback origins by default,
matching Ollama, and from a configured origin list otherwise; a request whose
`Origin` is outside the list is refused before any work, JSON routes require
`Content-Type: application/json` so a browser cannot trigger inference or a
release with a no-preflight request, and on a loopback binding the `Host`
header must name a loopback address, the machine's hostname or a configured
name, the DNS-rebinding guard Ollama applies. A wildcard origin is accepted
only on a loopback binding with a credential configured; anonymous plus
any-origin would let any web page drive local inference. M3's chat route
listens on loopback and the tailnet by default, without a credential, its
Host guard accepting the node's tailnet addresses and MagicDNS names, and
on any address configured explicitly, also without one (D-097).

**Time to first byte and keepalives.** A model switch can take many seconds
(D-036), so for requests selecting SSE streaming the front door sends response
headers and the first protocol event as soon as the request is validated and
admitted, before weights load, then keepalives at a pinned interval:
`ping` events on Messages, SSE comment
lines on Chat Completions and Responses. Ollama's NDJSON has no keepalive
frame; that profile's clients tolerate load time by design and the tested
profile records the bound. Long switches are never signalled through
`retry-after`.

M3's chat route does this for Chat Completions now (D-097): `: keepalive`
comment lines every 15 s without output, from the headers on, through the
queue, a swap and prefill. A stream that waits 15 s in the queue is
admitted then, with its headers and role chunk, so the queue counts as
admission for it; a stream admitted within 15 s keeps the 400s before
headers. Since D-102 (2026-10-03) the route's queue has no count and no
wait by default, so it sends no 429; an owner who sets `[client]
max_queued` or `queue_wait_seconds` gets the 429 below for those limits.
A stream whose client stops reading pauses at its next completed step
(backpressure) instead of being cut off.

Non-streaming requests, including `stream: false`, receive one JSON result
or protocol-shaped JSON error; hold headers until the outcome is known and
never send SSE keepalives. Pin and test each client's non-streaming timeout
bound separately. Document when long switches exceed that bound instead of
silently enabling streaming. A server request deadline, where one is
configured, produces a protocol-shaped 504 before headers and initiates
completion-safe cancellation; disconnects also initiate cancellation, never
premature backing reclamation. Pre-admission queue expiry, where configured,
remains 429. By default (D-102) neither applies: a non-streaming request
waits its turn and runs to its end, its client's own timeout the only
clock. A timeout does not authorize automatic replay or promise
exactly-once inference (D-047).

Documented streaming client bounds the profiles must stay inside:

| Client | Documented bound | Consequence |
| --- | --- | --- |
| Claude Code | Aborts a stream silent for 300 s; pings and comment lines count as traffic | Keepalive interval well inside that, including before the first token |
| Claude Code | `retry-after` above 60 s stops retries; integer seconds only | Admit and stream through a switch; 429/503 carry `retry-after` of at most 60 |
| Claude Code | Model discovery times out after 3 s and fails on any redirect | `/v1/models` answers from the catalog at the exact base URL |
| Codex | Stream idle timeout 300 s by default; 4 request retries, 5 stream retries | Same keepalive rule; the duplicate-retry policy must expect several re-attempts of one turn |

**Admission outcomes and HTTP status.** Before headers are sent:

| Outcome | Response |
| --- | --- |
| Malformed request, unsupported semantic feature, context exhaustion | 400 in the protocol's error shape, using documented phrases where a client acts on them |
| Missing or invalid credential; operation not permitted | 401 / 403 |
| Unknown model ID | 404 in the protocol's shape (`model_not_found`, `not_found_error`, Ollama's `model 'x' not found`) |
| Known model with no prepared artifact on any node | 503 with `x-should-retry: false`; the message names the install job route; inference never downloads |
| Oversized request or headers | 413 before expensive work |
| Queue full, maximum queue wait exceeded, over budget now | 429 with integer `retry-after` of at most 60 and `x-should-retry: true`; only for limits an owner configured (`[client] max_queued`, `queue_wait_seconds`; none by default, D-102) or a client asked for (`llmp-max-queue-wait`, D-149; a stream whose head already went out gets its in-stream error instead), and the message names the key or header |
| Overloaded or draining | 503 with `retry-after` of at most 60 (a request's memory past what the request memory has free now, too many connections for the descriptors, the runtime stopping); a request larger than the whole request memory is a 413 |
| Switch, warm or prefill in progress | Not an error: for SSE, admit, send headers and the first event, keep alive; for non-streaming, await the JSON outcome (within a configured request deadline, D-047; none by default, D-102) |
| Non-streaming server request deadline expires | Only with `[client] deadline_cap_seconds` set (D-102): 504 in the protocol's JSON error shape before headers; initiate completion-safe cancellation (D-047) |

For streaming responses, after headers, failures use the protocol's in-stream error form and terminate
without a success marker. Retried requests are not proof that an earlier
attempt stopped; the duplicate policy in the shared section applies.

**Advisory signals from standard clients.** These steer policy and never
identify a conversation or grant retention (D-031):

- `x-claude-code-request-class`: `main`, `subagent`, `workflow` and
  `compaction` are interactive; `auxiliary` is background (D-042 priority).
  Both this and the next header are opt-in hint headers (see the client
  table); absence means default policy.
- `x-claude-code-context-compacted`: drop retention of the prior continuation.
  The pre-compaction prefix is no longer in the request, so the continuation
  is located by affinity through the `x-claude-code-session-id` and
  `x-claude-code-agent-id` values Claude Code sends on every request, within
  the caller's authorized scope; with no match the signal is a no-op. This is
  release, not erasure; shared-prefix retention and admitted work are
  untouched (D-041 close semantics), so a forged signal costs at most a
  recomputation.
- Llmpalooza's own request-control extensions (D-149), which no standard
  client needs: `llmp-request-class: interactive | background` (the D-042
  class, winning over the hint above), `llmp-max-queue-wait: <seconds>` (a
  request that never started is refused once it has waited that long) and
  `llmp-progress: true` (SSE comment progress events, which every protocol's
  parsers skip); runtime-serving.md "Request control".
- Llmpalooza's own release extensions (D-148), which no standard client
  needs: the `llmp-continuation` response header names the conversation's
  opaque lineage handle, `POST /llmp/v1/continuations/close`
  `{"handle":"…"}` releases it (same 200 for any handle), and the
  `llmp-retain: final | none` request header marks a final turn or keeps a
  request's own continuation out. Claude Code's `auxiliary` class means
  `none`. Clients that send none of these are served unchanged.
- `cache_control`, `prompt_cache_key` and OpenRouter's `session_id`, `user`
  and `metadata` (D-046): retention, affinity and attribution preferences,
  never authorization.
- A successful Ollama request with positive `keep_alive` replaces the
  resolved model's advisory deadline, even if shorter. Zero withdraws the
  preference. Omission leaves an existing deadline alone. Negative durations
  are refused. The driver passes the deadline or withdrawal to backends
  that support weight preferences. The native node currently uses its normal
  reclaim order and reports the hint without pinning or forcing an unload.
  Other consumers' leases and admitted work are unchanged.

D-055's [retention policy](retention-policy.md) fixes how these signals act
on retained state: breakpoints nominate shared-prefix boundaries only inside
the leading system/tool segment, hosted-cache TTLs are ignored, and
`keep_alive` concerns weight residency, not conversation state.

**Alias echo and extensions.** The response `model` field echoes the
requested alias exactly, and the resolved immutable artifact identity travels
in a llmpalooza response header and in native discovery and diagnostics. Llmpalooza
extensions travel as namespaced request and response headers on every
protocol, and as namespaced body fields only where the protocol tolerates
unknown keys. D-062 sets the lowercase `llmp-` header prefix and a single
top-level `llmp` body object; M5 fixes the individual names. The first
member in use (slice P3a-3c) is `llmp.images`: on a vision model's
response, each image's fit as the server applied it (`source` and
`fitted` sizes, `rows`, the `detail` asked for, the context's linear
`scale`, 1 when none applied, and `kept`, true when the image keeps the fit
an earlier turn of its conversation gave it; docs/runtime-serving.md,
"Vision encoders"),
the last key of a chat completion and of an Anthropic message, and of the
streamed finish chunk and `message_delta`. OpenAI's `image_url.detail`
(`auto`, `low`, `high`) is honoured; another value is a 400.

**Audio (slice P4).**

- **Input.** On an audio model, Chat Completions take OpenAI's
  `input_audio` parts (`{"data": <base64>, "format": "wav"}`; inline only).
  Chat, transcription and translation accept WAV in every build. The media
  module also reads MP3, FLAC, Ogg Opus or Vorbis, ADTS AAC and M4A.
  Anthropic's Messages API defines no audio content block, so none is
  taken there.
- **`llmp.audio`.** The second `llmp` member. For each clip it gives:
  - its container, source rate, channels, bits and seconds;
  - whether it was downmixed;
  - the resample applied (`from`, `to`, `resampler`; `null` when none);
  - the window's seconds, and the windows' count and rows.

  It is placed where `llmp.images` is.
- **`/v1/audio/transcriptions`.** Follows OpenAI's request shape: JSON or
  `multipart/form-data` with `file`, `model`, `language`, `prompt`,
  `response_format` (`json`, `text`, `srt`, `vtt`, `verbose_json`) and
  `temperature`. The `json` and `verbose_json` bodies add `llmp.audio`;
  `verbose_json` reports the detected or supplied language when available.
  Request `segment` and/or `word` with repeated `timestamp_granularities[]`
  or `timestamp_granularities` fields (JSON uses an array). Segments are the
  default. Explicit granularities that the model cannot provide receive
  `400 unsupported_parameter`. Whisper segments cover the
  actual decoded windows and do not locate individual words. Subtitles use
  one cue per timed segment or one over the clip for whole-utterance text.
  With the default JSON format, `stream=true` sends SSE
  `transcript.text.delta` events followed by `transcript.text.done` with
  the full text. Whisper emits per completed window and chat models emit
  as text becomes available. A model that does not transcribe is a 400
  (`invalid_model_type`), and audio that cannot be decoded is a 400
  (`invalid_media`).
- **`/v1/audio/translations`.** Multipart upload with the same response
  formats and no `language` field. The target is English. Only models with
  `llmp.translation` accept this route. Whisper large-v3-turbo and current
  audio chat models refuse it with `400 invalid_model_type`.
- **Discovery.** `/v1/models` entries carry D-046's
  `architecture.input_modalities` (`"audio"` on an audio model) and
  `output_modalities`, and `llmp.transcription` on a model that
  transcribes.

**Speech (slice P6a-2g).**

- **`/v1/audio/speech`.** OpenAI's request shape: `model`, `input`,
  `voice` (the model's own speakers; OpenAI's voice names are a 400 that
  lists them, never mapped to a speaker), `instructions`,
  `response_format` (defaults to `wav`, with `pcm` and the media formats below),
  `speed` (0.25–4, omitted or null means 1) and `stream` (boolean).
  Kokoro controls duration directly. Other engines use waveform similarity
  overlap-add. Streaming uses chunked HTTP/1.1 with `stream_format: "audio"`.
  WAV and PCM carry signed 16-bit mono at the model rate.
  The media module also supports `flac` (16-bit), `opus` and `ogg` (both Ogg
  Opus at 48 kHz), `aac` (ADTS) and `m4a` (AAC in MP4). AAC uses 48 kHz
  when the model rate is outside the MPEG-4 sample-rate table. Discovery lists
  `capabilities.speech_formats`. The media module also encodes `mp3`
  (`audio/mpeg`, 64 kb/s mono, resampled to 48 kHz for unsupported rates).
  Streaming PCM, MP3, ADTS AAC and Ogg Opus deliver each sentence as it
  finishes. MP3 and AAC include codec padding at sentence boundaries. Ogg
  players must support chained logical streams. WAV, FLAC and M4A deliver
  chunks after the complete file is finalized. SSE speech framing returns 400.
  Extensions: `language`, `seed`, `temperature`, `top_k`, `top_p`,
  `repetition_penalty` (absent: the model's generation defaults; one
  setting applies to the talker and the code predictor alike), and voice
  cloning via `reference_audio` (base64 or `data:` URI WAV clip) with
  optional `reference_text` (transcript of the reference clip; passing
  `reference_text` without `reference_audio` is a 400, and passing
  `reference_audio` to a model without bound cloning encoders is a 400
  `unsupported_parameter`).
  `instructions` to a checkpoint that takes none (Qwen3-TTS 0.6B, whose
  upstream drops it silently) is a 400, never ignored.
  Behaviour and limits: [runtime-serving.md](runtime-serving.md#speech).
- **Discovery.** A served speech model's `/v1/models` entry carries
  `architecture` `{"input_modalities":["text"],"output_modalities":["audio"]}`
  and `llmp.speech`.

**Video generation (`/v1/videos`, M3.5 P8 / C8).**

- **`POST /v1/videos`.** Asynchronous video generation job submission for
  served video diffusion pipelines (`LTX-2.5`, `MiniMax-H3`), supporting
  text-to-video (T2V) and raw-image image-to-video (I2V). Returns a job
  record with its `id` and lifecycle status (`queued`, `running`,
  `completed`, `failed`, `cancelled`; client disconnect / cancel maps to
  `499 → kCancelled`). Models that do not generate video refuse with `400`
  (`invalid_model_type`).
- **`GET /v1/videos/{id}`.** Returns current JSON job status and metadata
  (`404` `job_not_found` when unknown or expired).
- **`GET /v1/videos/{id}/content`.** Downloads the generated MP4 bytes
  (loaded on a background worker thread off the HTTP event loop so large
  spilled MP4 reads never stall other requests).
- **`DELETE /v1/videos/{id}`.** Cancels a queued or running video job and
  deletes its job record (`{"id":...,"deleted":true}`; `404` `job_not_found`
  when absent).

**Structured schema decisions (`/v1/systemone`, M3.5 P1c).**

- **`POST /v1/systemone`.** Native structured-decision endpoint for
  schema-decision compositions (`SystemOne-2.0-Mini-0413`). Takes `model`,
  schema/decision fields, text inputs, and optional inline base64 / data-URI
  `images`. Refuses `videos` (`400` `unsupported_media`), `stream=true`
  (`400`), and non-decision models (`400` `invalid_model_type`).

## Shared correctness and limits

M3's minimal endpoint fixed its bounds in
[runtime-serving.md](runtime-serving.md#the-chat-route) (D-097), since
derived from real resources (D-102: memory, descriptors, the model's
context, a parser's stack; counts and times that bounded only abuse are
gone or owner options); M5's front door extends them to its routes the
same way. Before M5's front door accepts external input, specify the bound
and the resource it protects for request/header bytes, history, tools,
argument size, output, queued requests and stream buffers. Reject
oversized or unsupported input before expensive work. Test
malformed JSON, invalid tool links, unsupported modalities and unavailable
models. No prompt/tool payload logging by default. Usage and cache accounting
must reflect actual work; cache hints do not grant retention or identify a
conversation. Harmless metadata may be ignored only under a documented rule.
M3's route documents one (D-097): a field it does not know is ignored and
its name counted, never its value; a field it knows but does not
implement is refused whenever honoring it would change the answer.

Use protocol-shaped non-success errors before streaming; after streaming has
started use its error/failure mechanism and terminate without a success marker.
Client disconnect requests cancellation; release backing only after device/I/O
completion. Slow readers must not grow buffers without bound or hold the
catalog lock across waits. Keepalives indicate liveness, not inference progress.
Do not silently replay an uncertain execution when a client or node disconnects
(D-037). Retried requests are not proof that an earlier attempt stopped.

## Acceptance owed in M5

1. Pin each client build, provider/SDK version where applicable, model artifact,
   tokenizer/template and complete configuration; keep credentials out of the
   report. Record supported and disabled features. Begin with OpenCode's chat
   profile, then Codex's Responses and Claude Code's Messages profiles.
2. Run text chat, incremental streaming, cancellation, and a complete
   client-executed tool round trip through each claimed profile. Exercise two
   calls, fragmented JSON/UTF-8, long arguments, token limits, error paths,
   context exhaustion/compaction, auxiliary requests and model selection.
   Use opt-in synthetic traffic captures outside Git; retain aggregate evidence.
3. Test each route's JSON/SSE schema independently even if only one named client
   is needed for the existing M5 end-to-end gate. A passing client does not
   certify another; publish a per-version/profile support matrix.
4. Resolve Cursor's custom endpoint, model selection, exact routes, streaming,
   tools and reachability with an owner-enabled test deployment. Until then,
   retain the explicit compatibility gap. Do not claim Tab support.
5. Challenge disconnects during tool emission, duplicate retries, slow readers,
   admission failure after headers, unknown beta fields and oversized inputs.
   Add M6's A→B→A trace through a validated client, without session extensions.
6. Verify the D-045/D-047 contract: discovery answers inside the client bound with no
   I/O; an induced switch longer than the keepalive interval completes through
   each streaming protocol with a defined keepalive. Non-streaming calls
   through each route return one valid
   JSON result after a switch, or a JSON 504 on server deadline expiry, without
   SSE bytes or premature success headers. Verify safe cancellation on deadline
   and disconnect. Each status-table row produces the documented client
   behavior, including Claude Code's thinking, signature and prompt-too-long
   recovery paths; side requests cause no extra switches under the default
   alias; a named client works on loopback without a credential, ignoring a
   placeholder one; cross-origin requests from a non-listed origin are
   refused. Two checks wait for their scope: in M6, with D-041's close,
   `x-claude-code-context-compacted` (hint headers enabled in the pinned
   profile) releases the prior continuation while a shared prefix stays
   reusable; in M4.1, with the Ollama profile, an Ollama-native client works
   on loopback without a credential and its separate load-time bound holds.

7. Verify D-047 storage validation: omitted/false `store` succeeds with full
   history, while true, non-boolean values and non-null continuation references
   fail before admission. When reasoning support lands (M7), test current vLLM's
   `reasoning` and any separately advertised legacy spelling, plus the pinned
   OpenRouter SDK's preservation of `format: "unknown"` signed blocks through
   streamed tool calls and subsequent tool-result requests. Check text,
   signatures, ordering and indices, not just visible final answers.

Provenance: written and reviewed 2026-09-22 on the x86-64 workstation from
live documentation; no runtime, client or Spark test was possible because no
endpoint exists. Handoff and review notes travel with the commit (workflow.md).

### Chat candidates and predicted output (M4.1 A3)

Chat Completions accepts integer `n` from 1 through 16, further limited by
the model's advertised slot count when known. Siblings enter the common
cohort with seeds offset by choice index. They can reuse identical prompt
tokens. For `n > 1`, sharing prefill work requires eligible concurrent text
prompts, prefix support, enabled retention with available capacity, and a
common prefix of at least 256 tokens or the configured minimum, whichever
is larger. Otherwise siblings may prefill independently.
Non-streaming choices are ordered by index. SSE choices can interleave and
share a single final usage event when requested and one `[DONE]`. Usage
counts the prompt once and sums generated tokens.

A `prediction` of type `content` takes a string or an array of text parts
concatenated without separators, up to 1 MiB. Tokenization adds no BOS or
EOS. The history proposer can offer these IDs when history verification is
active. Ordinary target decoding remains available otherwise. Each choice
counts predicted IDs equal to committed IDs at the same output position as
accepted and all other predicted IDs, including any unused tail, as rejected.
The two counts appear under `usage.completion_tokens_details`.

Save the `config` object returned by `GET /llmp/v1/client-config?client=pi`
as `~/.pi/agent/models.json`. It uses Pi's OpenAI Completions provider,
disables storage and developer-role messages, and advertises reasoning,
vision and context per chat alias. For `client=hermes`, merge the object into
`~/.hermes/config.yaml` (JSON is valid YAML). The custom provider lists chat
contexts. Vision, embedding, speech, transcription and rerank settings
depend on the advertised model roles. Rerank needs a serving registration.
Live client loops and optional provider support still need acceptance tests.

## Retrieval and moderation (M4.1 B2)

These JSON POST routes share inference authentication, request memory,
cancellation and model aliases. Check each model's `capabilities.endpoints`,
`rerank` and `moderation` before selecting a pipeline. Discovery lists the
routes even when no installed model can serve them. Native Qwen3-Reranker and
Qwen3Guard-Gen have [real-weight comparisons](model-support.md). D-142
phase qualification remains open.
Unavailable pipelines return errors without scores or verdicts.

- TEI `/embed` accepts `inputs` (one text or a list), optional `model`,
  `dimensions`, `normalize` (default true) and `truncate` (default true).
  Both TEI routes trim the end by default. `truncation_direction` accepts
  `Left` (drop the start) or `Right` (drop the end), also in lowercase.
  A named prompt is unsupported. Optional nulls act like omitted fields.
  It returns a list of vectors. Cohere `/v2/embed` takes `model` and `texts`,
  optional `embedding_types` (only `["float"]`), `truncate` (`NONE`, `START`
  or `END`, default `END`), `output_dimension` and the text `input_type` hint.
  The server counts `input_type` as ignored because the current
  encoder embeds the supplied text verbatim without adding task prefixes.
  The response includes `embeddings.float`, texts and input token usage.
- Jina/vLLM `/v1/rerank` and Cohere `/v2/rerank` take `model`, `query` and
  `documents` (strings, also single-field `{"text":"..."}` objects on v1).
  Results use original indices and descending relevance, preserving input
  order on ties. Positive `top_n` limits the list and `return_documents`
  includes document text. V1 also accepts one document string, optional
  `user` and `top_n: 0` for all results. V1 reports token usage. V2 defaults
  to end truncation and reports search units.
  Chunking and field selection options return 400.
- TEI `/rerank` accepts `query`, `texts`, optional `model`, `raw_scores`,
  `truncate`, `truncation_direction` and `return_text`. It returns an array of indices and scores
  with optional text.
- OpenAI `/v1/moderations` accepts optional `model` and text `input` (one or
  a list). Each verdict supplies `flagged`, `categories` and `category_scores`.
  On this route and TEI rerank, omitting the model requires a compatible
  configured default or exactly one compatible installed model.

## Local files, batches and SD WebUI (M4.1 B1)

Upload multipart `file` and `purpose` with `POST /v1/files`. List with
`GET /v1/files` (`purpose`, `after`, `limit` 1–10000, `order` asc or desc).
Use `GET` or `DELETE /v1/files/{id}` for metadata or removal and
`GET /v1/files/{id}/content` for bytes. Files belong to the presenting
API key. Keyless clients share one scope. Anonymous uploads live under
the configured spill directory (or the system temporary directory) until
deletion or server shutdown. The next file or batch operation removes
generated files past the configured memory retention period.
ServerOptions defaults allow 256 files,
64 MiB each, 512 MiB total, subject to request memory and HTTP body limits.
Invalid input returns 400, missing files 404, excessive size 413 and
exhausted storage 507.

Chat accepts `file.file_id` for documents, `image_url.file_id` for images
and `video_url.file_id` for videos. Responses accepts `input_file.file_id`,
`input_image.file_id` and `input_video.file_id`. Messages
image and document blocks take `source: {"type":"file","file_id":"file-…"}`.
Image fitting uses the same content and conversation digests as inline input.

Upload JSONL with purpose `batch`. Each line needs a unique `custom_id`,
`method` POST, matching `url` and non-streaming `body`. Submit to
`POST /v1/batches` with `input_file_id`, `completion_window` of `24h`,
optional string metadata and an `endpoint` of `/v1/chat/completions`,
`/v1/responses` or `/v1/embeddings`. GET the collection or an individual
`/v1/batches/{id}` for counts and output/error file IDs. POST to its
`/cancel` suffix to stop. One item runs at a time in the background class.
Admission needs two free file slots for output and errors. Transient
429 and 503 responses retry with backoff within the completion window.
Defaults allow 50000 items per batch and 64 records, recycling only the
submitting principal’s oldest finished record on admission. Jobs and
results do not survive restart.

Under `/sdapi/v1`, GET `samplers` and `schedulers` list the model defaults.
GET `progress` reports active job count and decode steps for the first
active generation. Each step counts once per image in the current wave.
POST `interrupt` cancels queued SD jobs for that key and stops running jobs
at backend checkpoints. POST `interrogate` takes a base64 `image` and
prefers the default model when it supports vision chat. Otherwise it uses
the first compatible model or returns 503 when none is configured.
External client and real-model acceptance is pending.

## ComfyUI, Wyoming and LAN discovery (M4.1 E1)

The [ComfyUI custom nodes](../tools/comfyui_llmp/README.md) use the models,
chat completions, image generations and image edits routes. The separate
[Wyoming adapter](../tools/llmp_wyoming.py) uses the same standard-library
HTTP client. Both read `LLMP_BASE_URL` (default `http://127.0.0.1:8114/v1`)
and optional `LLMP_API_KEY` from their own process environment. They bypass
environment proxies and allow up to ten seconds to connect. Set
`LLMP_TIMEOUT` in seconds to limit socket waits during inference. Reads
have no timeout by default.

Run `python3 tools/llmp_wyoming.py --language en` for an English deployment.
Repeat `--language` for languages supported by the configured models. Omit
it to leave the language list empty. Connect Home Assistant's Wyoming
integration to `127.0.0.1:10300` on the same host. Use `--host` and `--port`
to change the listener. Wyoming TCP has no authentication or encryption.
Only expose it on a trusted network. The adapter closes idle TCP connections
after 30 seconds of waiting for client input. Its 256 MiB PCM budget allows
four simultaneous sessions with room for two 32 MiB buffers each.

On `describe` the adapter checks `/v1/models` for explicit transcription and
speech endpoints. ASR names are model IDs. TTS voices are `model/speaker`
from `llmp.speech_voices` and require `llmp.speech_sample_rate` for playback.
The adapter buffers at most 32 MiB of mono or stereo PCM16 per utterance,
wraps it in WAV and sends a JSON transcription request. Synthesis forwards
`speed` (default 1) and returns mono PCM16 in Wyoming chunks after receiving
the full response (also limited to 32 MiB). SIGINT or SIGTERM stops the
listener and ends active connections.

LAN discovery is off by default. For example, configure an existing LAN
address and restart the server.

```toml
[client]
bind = ["loopback", "192.168.1.5"]
mdns = true
```

The server publishes `_llmp._tcp.local` and `_openai._tcp.local` on each
listening non-loopback IPv4 interface via UDP 5353. A wildcard bind includes
all such interfaces. TXT fields give `path=/v1`, the build `version` and
`scheme` (http or https). Discovery does not change bindings, credentials
or TLS certificates. A loopback-only or IPv6-only listener logs a warning
and stays undiscoverable. Shutdown sends zero-TTL withdrawals. Live ComfyUI,
Home Assistant and LAN client acceptance remain open.
