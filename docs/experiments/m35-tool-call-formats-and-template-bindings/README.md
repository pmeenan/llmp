<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Tool-Call Formats and Template Hash Bindings (Spike 39)

This experiment report documents the design, implementation, and empirical verification of the M3.5 plan item **"M3.5 Tool-Call Formats and Template Hash Bindings"** (`m35-tool-call-formats-and-template-bindings`; Spike 39; `docs/plan.md` lines 1128–1204; `docs/flare-assessment.md` §5 & §11).

## Prospective Protocol Reference

- **Protocol SHA-256:** `f37dafff7c6f90ef7ceef6ed9c8cae5a590c3c7de3ee059685d8087ac4f5ebc2`

## Objective & Requirements

Add declarative `ToolCallFormat` definitions and `ToolInterpreter` support for the M3.5 model families' tool-calling protocols (`GlmToolCalls`, `MistralToolCalls`, `HarmonyToolCalls`, `AtemToolCalls`, `KimiToolCalls`, and `QwenJsonToolCalls`), and register the verified chat-template SHA-256 digests in `ToolCallsForTemplate(std::string_view sha256)` (`src/chat/tool_calls.{h,cc}`) so interpreted and native chat templates bind to their exact tool-call grammars and opener spellings.

## Architectural & Grammar Design

1. **Empty `name_end` in Tagged Parameters (`GlmToolCalls`):**
   - Format: `<tool_call>{name}<arg_key>{k}</arg_key><arg_value>{v}</arg_value></tool_call>`
   - In GLM's grammar, the function name is directly followed by `<arg_key>` (or `</tool_call>` if the call has no parameters), with no separating delimiter or whitespace.
   - `TaggedEnd`: When `format_.name_end.empty()`, finds the earliest occurrence among `{parameter_begin, call_end, aliases}` without consuming it, advancing `phase` from 0 to 1 with `boundary.size == 0`.
   - `ParseCall`: Extracts `name` up to the earliest parameter boundary or call end.
   - `CallStep`: Name constraint verification inspects `all` against the candidate function names. When `candidate.starts_with(name)` and `all` extends past `candidate`, validates that the remaining text starts with one of the boundary markers.
   - `ValidateNames`: Ensures active function names contain no whitespace or boundary marker collisions and round-trip through `name_end.empty()`.

2. **Multi-byte `name_end` ending in `'{'` and Empty `call_end` in Object Notation (`MistralToolCalls`):**
   - Format: `[TOOL_CALLS]{name}[ARGS]{"k":v...}[TOOL_CALLS]...`
   - `name_end = "[ARGS]{"`, `call_begin = "[TOOL_CALLS]"`, `call_end = ""`.
   - `ObjectEnd`: Matches `format_.name_end` and sets `tag_name_end = name_at + format_.name_end.size() - 1`, positioning the object cursor directly at the opening `'{'`. When `format_.call_end.empty()`, the call is completed as soon as `ToolObjectCursor::State::kDone` is reached at the balanced top-level `}`.
   - `ParseCall`: Object argument parsing starts at `end + format.name_end.size() - 1`.
   - `ToolInterpreter` constructor: Explicitly permits empty `call_end` when `arguments == ToolArguments::kObjectNotation`.

3. **Call-Index Suffix Stripping in Function Names (`KimiToolCalls`):**
   - Format: `<|tool_calls_section_begin|><|tool_call_begin|>functions.{name}[:idx]<|tool_call_argument_begin|>{"k":v...}<|tool_call_end|><|tool_calls_section_end|>`
   - `ToolCallFormat` adds `bool strip_call_index = false;`.
   - When enabled (`KimiToolCalls`):
     - `ParseCall`: Strips an optional `:digits` suffix (e.g. `lookup:0` $\to$ `lookup`, `get_weather:42` $\to$ `get_weather`).
     - `CallStep`: Constrained-choice checking (`kRequired` or `kNamed`) matches function names before the colon and allows digits after the colon up to `name_end`.
     - `Allows`: Seamlessly validates both indexed (`functions.lookup:0`) and unindexed (`functions.lookup`) call forms.

4. **Non-Bare JSON Envelopes (`QwenJsonToolCalls`):**
   - Format: `<tool_call>{"name":"...","arguments":{...}}</tool_call>`
   - `arguments = ToolArguments::kJsonEnvelope`, `bare_envelope = false`, `call_begin = "<tool_call>"`, `call_end = "</tool_call>"`.
   - `Envelope`: In `Phase::kBetween`, accepts `'{'` and `'}'` so non-bare JSON envelopes step cleanly into the envelope object.
   - Constrained name checks in `CallStep`: Validates name constraints during generation for `kJsonEnvelope` when `(!end || final)`.

5. **Reasoning Boundaries & Control Sequences:**
   - `GlmToolCalls`: `reasoning_begin = "<think>"`, `reasoning_end = "</think>"`, `opener_ends_reasoning = true`.
   - `MistralToolCalls`: `reasoning_begin = "[THINK]"`, `reasoning_end = "[/THINK]"`, `opener_ends_reasoning = true`.
   - `HarmonyToolCalls`: `reasoning_begin = "<|channel|>analysis<|message|>"`, `reasoning_end = "<|end|>"`, `call_begin = "to=functions."`, `call_end = "<|call|>"`, `name_end = "<|channel|>commentary json<|message|>{""`, `opener_ends_reasoning = true`.
   - `AtemToolCalls`: `reasoning_begin = " to=self<|message|>"`, `reasoning_end = "<|eom|>"`, `block_begin = "<atem:function_calls>"`, `block_end = "</atem:function_calls>"`, `call_begin = "<atem:invoke name=\""`, `name_end = "\">"`, `call_end = "</atem:invoke>"`, `parameter_begin = "<atem:parameter name=\""`, `parameter_name_end = "\">"`, `parameter_end = "</atem:parameter>"`, `opener_ends_reasoning = true`.
   - `KimiToolCalls`: `reasoning_begin = "<think>"`, `reasoning_end = "</think>"`, `opener_ends_reasoning = true`.
   - `QwenJsonToolCalls`: `reasoning_begin = "<think>"`, `reasoning_end = "</think>"`, `opener_ends_reasoning = true`.

6. **Template SHA-256 Registrations (`ToolCallsForTemplate`):**
   All 40 verified template hashes in `src/chat/tool_calls.cc` bind to their exact format and archived checkpoint provenance:
   - **`JsonToolCalls` (2):**
     - `e10ca381b1ccc5cf...`: `nvidia/Llama-3.3-70B-Instruct-NVFP4@f792b707` (`tokenizer_config.json`)
     - `5816fce10444e03c...`: `bartowski/Llama-3.2-1B-Instruct-GGUF@067b946c` (GGUF `tokenizer.chat_template`; also `unsloth/Llama-3.2-3B-Instruct@006f5dcd`)
   - **`QwenToolCalls` (12):**
     - `a4aee8afcf2e0711...`: `Cloudflare/clef-flash@17f0b0ad` (`chat_template.jinja`; also `ggml-org/Clef-Flash-GGUF@4a192915`)
     - `575fb74f54ed264d...`: `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4@ff433f54` (`chat_template.jinja`)
     - `58933db77d3099b4...`: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4@bee75962` (`chat_template.jinja`; also `TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit@8bbcb5b6`)
     - `6521afc75afb0661...`: `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB@c6cc2e8f` (`chat_template.jinja`)
     - `853650bee57bf950...`: `benthecarman/MiMo-V2.6-Flash-RL-exl3@5ae87b83` (`chat_template.jinja`; also `XiaomiMiMo/MiMo-V2.6-Flash-RL@5711b268`)
     - `11ea52e156de38a4...`: `benthecarman/MiMo-V2.6-Flash-RL-exl3@5ae87b83` (`tokenizer_config.json`)
     - `182e77dd83bd8e9c...`: `ornith-ai/Ornith-1.5-35B-A3B@10fbf86f` (`chat_template.jinja`; also `ornith-ai/Ornith-1.5-35B-A3B-NVFP4@94e431d9`)
     - `e84f32a23fdda276...`: `TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP@81169a9b` (`chat_template.jinja`; also `prism-ml/Bonsai-27B-gguf@f10afb35`, `prism-ml/Ternary-Bonsai-27B-gguf@86e89f34`)
     - `f55f52930aa8bf44...`: `ornith-ai/Ornith-1.5-35B-A3B-GGUF@12393612` (GGUF `tokenizer.chat_template`)
     - `c3cf9e34abf4f9e3...`: `Mia-AiLab/Qwen3.8-Flash-Next-NVFP4@925d7be6` (`chat_template.jinja`; also `Qwen/Qwen3.8-27B-FP8@017b9c7a`, `nvidia/Qwen3.8-27B-NVFP4@482ca0f3`, `turboderp/Qwen3.8-27B-exl3@86b95530`, `turboderp/Qwen3.8-Flash-Next-exl3@69e33439`, `Cloudflare/clef@2f3de3dd`, `ggml-org/Qwen3.8-27B-GGUF@71bc7b62`, `prism-ml/Ternary-Bonsai-2-27B-gguf@b072e1d3`)
     - `12827f24b742ea4e...`: `unsloth/Qwen3.8-Flash-Next-GGUF@38bb39ee` (GGUF `tokenizer.chat_template`; also `unsloth/Qwen3.8-27B-GGUF@4ca72078`)
     - `5a38bfa058332662...`: `Qwen/Qwen3-Coder-30B-A3B-Instruct@b2cff646` (chat-template corpus)
   - **`QwenJsonToolCalls` (4):**
     - `45777d2e798aae1d...`: `Cloudflare/clef-omni@0db1cd26` (`chat_template.jinja`)
     - `cd8e9439f0570856...`: `blockblockblock/Qwen2.5-0.5B-Instruct-exl3-4.0bpw@7009334d` (`tokenizer_config.json`; also `Qwen/Qwen2.5-7B-Instruct@a09a3545`)
     - `d5495a1e5db06111...`: `Qwen/Qwen2.5-0.5B-Instruct-GGUF@9217f5db` (GGUF `tokenizer.chat_template`)
     - `a55ee1b1660128b7...`: `black-forest-labs/FLUX.2-klein-9B@92196c8e` (`tokenizer/chat_template.jinja`; also `Qwen/Qwen3-8B@b968826d`)
   - **`DsmlToolCalls` (4):**
     - `7d1356675e429ec4...`: `Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-2.9bpw@64ba41b6` (`chat_template.jinja`)
     - `b6f8261e0d132011...`: `unsloth/DeepSeek-V4-Flash-0731-GGUF@fbbb5b93` (drafter GGUF `tokenizer.chat_template`)
     - `e643c31fcec17f34...`: `unsloth/DeepSeek-V4-Flash-0731-GGUF@fbbb5b93` (target GGUF `tokenizer.chat_template`)
     - `872492071c22c8d2...`: `antirez/deepseek-v4-gguf@f71f23d5` (chat-v2 GGUF `tokenizer.chat_template`)
   - **`GemmaToolCalls` (8):**
     - `94899c0f917d93f6...`: `nvidia/Gemma-4-31B-IT-NVFP4@4135a98a`, `nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00` (`chat_template.jinja`)
     - `2dfbfc7d538912f4...`: `turboderp/gemma-4-26B-A4B-it-exl3@d20a0b40`, `turboderp/gemma-4-31b-it-exl3@37c1d76c` (`chat_template.jinja`)
     - `845f1ee48e39fc94...`: `unsloth/gemma-4-31B-it-GGUF@c1ac76e9`, `unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48`, `unsloth/gemma-4-12b-it-GGUF@fc034cff` (GGUF `tokenizer.chat_template`)
     - `241c50d86bdfe5e4...`: `unsloth/gemma-4-E4B-it-GGUF@bfc15c38`, `unsloth/gemma-4-E2B-it-GGUF@0314792d` (GGUF `tokenizer.chat_template`)
     - `ae53464bf3be2580...`: `google/gemma-4-31B-it@842da379`, `google/gemma-4-26B-A4B-it@4d7ae498`, `google/gemma-4-12B-it@707f0a3b` (`chat_template.jinja`)
     - `0a2c8073c878ab1d...`: `google/gemma-4-E4B-it@ee0ef602`, `google/gemma-4-E2B-it@3e22461f` (`chat_template.jinja`)
     - `6a1015c47ccfcfa6...`: `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic@ed35d7ab` (chat-template corpus)
     - `603a42db292c2527...`: `lmstudio-community/gemma-4-E4B-it-GGUF@99210a71` (chat-template corpus)
   - **`GlmToolCalls` (4):**
     - `34d5ee66b12fa644...`: `nvidia/GLM-5.3-Flash-NVFP4@da920bb0`, `TensorFold/GLM-5.3-Flash-MLX-4bit-MTP@76add2a3` (`chat_template.jinja`)
     - `41cff9af7b3a86c9...`: `brandonmusic/GLM-5.3-Flash-tr3-4bpw@5ab363a8` (`chat_template.jinja`)
     - `0c4099f3382d6c92...`: `local-inference-lab/GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD@dec48abd` (`chat_template.jinja`)
     - `d63ad536c3c81880...`: `unsloth/GLM-4.7-Flash-GGUF@0d32489e` (GGUF `tokenizer.chat_template`; also `zai-org/GLM-4.7-Flash@7dd20894`)
   - **`MistralToolCalls` (3):**
     - `de56319deee1deb2...`: `turboderp/Mistral-Small-4-119B-2603-exl3@2a11afcd`, `mistralai/Mistral-Small-4-119B-2603-eagle@9a8ea22d` (`chat_template.jinja`)
     - `6480e9efbdf1ab10...`: `nvidia/Mistral-Medium-3.5-128B-NVFP4@b8c66d20` (`chat_template.jinja`)
     - `a126eea7996a0ac9...`: `unsloth/Mistral-Small-3.2-24B-Instruct-2506@3ed8d341` (chat-template corpus)
   - **`HarmonyToolCalls` (1):**
     - `a4c9919cbbd4acdd...`: `openai/gpt-oss-120b@b5c939de`, `turboderp/gpt-oss-120b-exl3@2afc5709`, `ggml-org/gpt-oss-120b-GGUF@238abdd2`, `ggml-org/gpt-oss-20b-GGUF@ef9b12f2`
   - **`AtemToolCalls` (2):**
     - `114f55ebdc1804c1...`: `nvidia/Muse-Glimmer-30B-NVFP4@47818374`, `turboderp/Muse-Glimmer-30B-exl3@cbe266d6` (`chat_template.jinja`)
     - `cfc67e5f349f3769...`: `meta-models/Muse-Glimmer-30B-GGUF@70bf1b61` (GGUF `tokenizer.chat_template`)
   - **`KimiToolCalls` (2):**
     - `75e3cd76bd26b77c...`: `moonshotai/Kimi-Linear-48B-A3B-Instruct@e1df551a` (chat-template corpus)
     - `39e8c195b474c1a4...`: `moonshotai/Kimi-K2-Instruct@fd1984e2` (chat-template corpus)

## Verification Results

### Unit Test Suites

1. **`tests/unit/tool_calls_test.cc`:**
   - 4 new comprehensive test suites added:
     - `ToolCalls.M35TemplateHashLookupAndBindings`: Verifies all 29 template SHA-256 hashes resolve to their exact corresponding `ToolCallFormat` pointers, and verifies unknown hashes return `nullptr`.
     - `ToolCalls.M35ActiveNamesValidateAcrossAllNewFormats`: Verifies `ValidateNames` accepts valid function names and rejects colliding delimiters or syntax boundaries across all 6 formats.
     - `ToolCalls.M35StreamingPushAndEverySplit`: Verifies streaming `Push` and `Finish` for each format across single chunks, byte-by-byte streaming, and every 2-split boundary. Confirms call names, argument JSON, and emitted text.
     - `ToolCalls.M35AllowsAgreementAndConstrainedChoices`: Verifies sampling prefix probe `Allows` agreements under `kRequired` and `kNamed` tool choice constraints across all formats, including Kimi call index stripping and QwenJson JSON envelope constraints.
   - **Result:** All 57/57 tests passed cleanly (46 ms).

2. **`tests/unit/chat_test.cc`:**
   - Regression run covering all existing chat templates, renderer agreements, and intake limits.
   - **Result:** All 49/49 tests passed cleanly (1489 ms).
