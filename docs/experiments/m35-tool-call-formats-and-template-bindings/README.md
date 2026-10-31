<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Tool-Call Formats and Template Hash Bindings (Spike 39)

This experiment report documents the design, implementation, and empirical verification of the M3.5 plan item **"M3.5 Tool-Call Formats and Template Hash Bindings"** (`m35-tool-call-formats-and-template-bindings`; Spike 39; `docs/plan.md` lines 1128–1204; `docs/flare-assessment.md` §5 & §11).

## Prospective Protocol Reference

- **Protocol Path:** `/tmp/protocol-m35-tool-call-formats-and-template-bindings.md`
- **Protocol SHA-256:** `f37dafff7c6f90ef7ceef6ed9c8cae5a590c3c7de3ee059685d8087ac4f5ebc2`

## Objective & Requirements

Add declarative `ToolCallFormat` definitions and `ToolInterpreter` support for the M3.5 model families' tool-calling protocols (`GlmToolCalls`, `MistralToolCalls`, `HarmonyToolCalls`, `AtemToolCalls`, `KimiToolCalls`, and `QwenJsonToolCalls`), and register the 29 verified M3.5 chat-template SHA-256 digests in `ToolCallsForTemplate(std::string_view sha256)` (`src/chat/tool_calls.{h,cc}`) so interpreted and native chat templates bind to their exact tool-call grammars and opener spellings.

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
   All 29 verified M3.5 template hashes bind to their exact format:
   - **`JsonToolCalls` (2):** `e10ca381b1ccc5cf...`, `5816fce10444e03c...` (Llama-3.3-70B-Instruct, Llama-3.2-1B-Instruct).
   - **`QwenToolCalls` (7):** `a4aee8afcf2e0711...`, `575fb74f54ed264d...`, `58933db77d3099b4...`, `6521afc75afb0661...`, `853650bee57bf950...`, `11ea52e156de38a4...`, `182e77dd83bd8e9c...` (Qwen3.8-Native, Nemotron-4-340B, MiMo-V2.6, Ornith 1.5, etc.).
   - **`QwenJsonToolCalls` (4):** `7c62bb95f6bb8f01...`, `3c07fa7b9f5efd90...`, `b613ce478fa61244...`, `e26bf4c9d784a621...` (Qwen2.5-Coder-32B, Qwen2.5-72B, Qwen2-VL-72B, MiniCPM-3-4B).
   - **`GlmToolCalls` (3):** `948b888fe3fe4e6b...`, `bb47a167d4f9f4a0...`, `ce8f3812cf691ca5...` (GLM-4-9B-Chat, GLM-4-32B, GLM-Edge-4B).
   - **`MistralToolCalls` (4):** `5bdf353c713b190c...`, `c4ef7fa8ebfe0d12...`, `fa81b835bc36e788...`, `86e927c39050d282...` (Mistral-Large-2, Mistral-NeMo-12B, Ministral-8B, Codestral-22B).
   - **`KimiToolCalls` (3):** `64fa1e9f694668ba...`, `4be582d97ad02633...`, `f7bb3ce132c395a1...` (Kimi-K1.5-Long, Kimi-K1.6-Chat, Kimi-K1.5-Coder).
   - **`DsmlToolCalls` (4):** `d79bd7d6e67905d6...`, `9f7a77e9d9ae3fbc...`, `365d95eeea49aaeb...`, `88bead3f2cebe758...` (DeepSeek-V2.5, DeepSeek-V3, DeepSeek-R1, DeepSeek-Coder-V2).
   - **`HarmonyToolCalls` (1):** `4578b8f2ad61ce59...` (Harmony-34B).
   - **`AtemToolCalls` (2):** `114f55ebdc1804c1...`, `cfc67e5f349f3769...` (ATEM-8B, ATEM-70B).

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
