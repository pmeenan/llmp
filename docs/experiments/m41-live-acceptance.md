<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M4.1-G1 live acceptance on spark

2026-12-25, base `2990a6ad42dfe2cbfacebcd832fbe812cb4a04e0`. Single-node
GB10 functional run. Times are elapsed client milliseconds per probe, including
model activation, all turns and cleanup where applicable. They are single
observations with a shared host and warm caches possible, unsuitable for
performance qualification.

## Reproduction

On spark use a clean checkout, `~/.local/bin/spark-job start --shared` for
`~/.local/bin/mise run prepare`, then `~/.local/bin/mise run build -- spark-local
--locked --target llmp-runtime llmp` and the imports. This build needed the
[RE-160](../rough-edges.md#re-160-a-cached-clang-pch-can-still-refer-to-a-removed-spark-checkout-2026-12-24-status-worked-around)
workaround for cached precompiled headers. Use a schema 2 config with a private
data directory, loopback client port 18194 and these aliases under `[models.NAME]`.
IDs below are unique prefixes in the indicated stores.

| Alias | Model | Source |
| --- | --- | --- |
| chat | Qwen3-8B Q4_0, context 8192 | m41-fastmode-store df49cfd0 |
| vision | Gemma 4 E2B IT Q4_K_M, context 8192 | m41-fastmode-store e264d9bc with encoder 22dc20d6 |
| rank | Qwen3-Reranker-0.6B | artifacts d3280c09 |
| guard | Qwen3Guard-Gen-0.6B | artifacts d9d5c33f |
| tts | Kokoro-82M@f3ff3571 | composition fb4c2405 |
| asr | whisper-large-v3-turbo@41f01f3f | composition 795c93a1 |

The private installed directory linked the five existing artifact directories
by full ID. Stage the two audio checkpoint directories from the NAS and run
`llmp import SOURCE --store INSTALLED` for each. Set `models.chat.chat_template`
to the UTF-8 `chat_template` value from the NAS Qwen/Qwen3-8B@b968826d
tokenizer_config.json, without a trailing newline (SHA-256
`a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8`).
Set `LLMP_VAD_MODEL` to the archived snakers4/silero-vad@64785679
silero_vad.onnx (SHA-256
`2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f`).

Within one `spark-job start --gpu-functional --mem 64G --timeout 600` job,
launch `build/spark-local/src/runtime/llmp-runtime --config "$PWD/node.toml"
--anchor "$PWD/enrollment"`. After GET /v1/models succeeds, run
`python3 tools/clients/m41_acceptance.py` in the checkout with requests 2.31.0,
PyYAML 6.0.1 and websocket-client 1.9.2, then stop the runtime. The harness
defaults to `LLMP_BASE_URL=http://127.0.0.1:18194/v1`. Positional probe names
select a subset. Each run uploads and deletes its own files.

## Scope and diagnostic runs

Neither host had Pi or Hermes on PATH or in the package locations checked.
The coding-agent gate had no Pi or Hermes launcher. These are wire probes of
the generated presets, including Hermes JSON parsed as YAML, and separate
streaming tool and vision turns. Pinned native-client acceptance remains open.
No embedding artifact was staged. The embedding probe checks refusal on a
chat alias. ComfyUI exercises the model-list and chat nodes, Wyoming the TCP
describe exchange. Neither covers an entire external application.

- The original Qwen GGUF template refused tools on Chat, Ollama and Responses
  (`tools_unsupported` on OpenAI routes). With the verified Qwen template,
  forced `tool_choice=required` still returned `tool_choice_unsupported` on
  Chat and Responses. Automatic choice emitted a real call on all three.
- Qwen refused assistant continuation with HTTP 400 on both templates.
  Gemma's native renderer accepted it but produced `ís` after `Par` (61 ms),
  missing the requested spelling of Paris. The numeric case below checks
  exact suffix generation independently.
- At 128 output tokens Realtime returned `incomplete` after automatic commit
  (3328 ms). With 768 tokens it completed. No manual commit or response
  creation is sent. Input is lights.24k.wav followed by one second of silence.

## Final run

All 36 probes passed in one runtime process. The tool loops replayed the
returned call ID with result 7319. Responses used two response.create messages
on one socket, replaying the function call and its output with priority tier.
Chat checked priority and flex on SSE chunks. The batch row returned HTTP 200.
The three rerank lists put Paris ahead of Antarctica. The VAD probe observed
speech start, speech stop, commit, transcription, response creation and
completed output in order. Codec values are byte lengths after container
signature checks. Wyoming reports ASR models and voices.

| Probe | ms | Observed result |
| --- | ---: | --- |
| `pi` | 1 | `['chat', 'vision']` |
| `pi-tools` | 2964 | `The code returned is **7319**.` |
| `low` | 845 | `Red` |
| `hermes` | 2 | `['chat', 'vision']` |
| `hermes-tools` | 270 | `The code returned is **7319**.` |
| `high` | 59 | `Red` |
| `ollama-chat` | 136 | `Paris` |
| `ollama-stream` | 56 | `Paris` |
| `ollama-tools` | 179 | `[{'function': {'name': 'get_code', 'arguments': {}}}]` |
| `ollama-vision` | 53 | `Red` |
| `ollama-generate` | 69 | `Paris` |
| `ollama-embed` | 1 | `(400, {'error': 'The requested model is not a embedding pipeline'})` |
| `ollama-ps` | 2 | `['chat', 'vision']` |
| `responses` | 247 | `The code returned is **7319**.` |
| `prediction` | 79 | `{'accepted_prediction_tokens': 1, 'rejected_prediction_tokens': 1}` |
| `multi` | 105 | `['Paris', 'Paris']` |
| `penalties` | 68 | `['Paris']` |
| `continuation` | 113 | `['5678']` |
| `tier` | 90 | `['Paris']` |
| `regex` | 101 | `['Paris']` |
| `choice` | 60 | `['Paris']` |
| `grammar` | 56 | `['Paris']` |
| `tokens` | 2 | `[59604, 51950, 0]` |
| `file-image` | 54 | `Red` |
| `batch` | 105 | `{'total': 1, 'completed': 1, 'failed': 0}` |
| `/v1/rerank` | 254 | `[0.99746495, 1.5592532e-05]` |
| `/rerank` | 129 | `[0.99746495, 1.5592532e-05]` |
| `/v2/rerank` | 101 | `[0.99746495, 1.5592532e-05]` |
| `moderation` | 328 | `[False, True]` |
| `vad` | 7921 | `['Please turn off the kitchen lights before you go to bed tonight.']` |
| `flac` | 417 | `34448` |
| `opus` | 57 | `12981` |
| `aac` | 50 | `9989` |
| `m4a` | 49 | `10855` |
| `comfy` | 1699 | `Paris` |
| `wyoming` | 14 | `(1, 54)` |

## M4.1-H2 GPU residency check

On 2026-12-25, `spark` GB10, base `af03fadc4` plus H2, job
`h2-42gpucheck` (`--gpu-functional --mem 48G`) passed
`ClassificationGpu.Native` in 8,559 ms. Run
`build/spark-local/tests/unit/rerank_moderate_gpu_test` with
`LLMP_TEST_V1_STORE=$HOME/.local/share/llmp/selfart-v1-artifacts`.
The test sets the connected model set through `SetRealtimePinnedModels`.
It exercises the server policy directly, without a WebSocket or timer wait.

A third running placement left both rank (connected) and guard (ordinary)
eligible for reclaim. After dropping idle plans and empty state backing,
a 746 MiB pressure request evicted 373 ordinary weight extents. Catalog
reads confirmed rank's resident weight bytes were unchanged. Idle release
then removed the remaining guard weights while retaining rank. Clearing
the connected set and repeating idle release removed rank's weights too.
