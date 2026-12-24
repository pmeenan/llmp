<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Tool-call interpretation

The M3.5 implementation connects the protocol-neutral interpreter to Chat
Completions intake, shared rendering, common generation and route events.
A bounded qualification passed on 2026-10-22 (six native Qwen API
transactions and one OpenCode task; [D-097's amendment](decisions.md) and
[the results](experiments/m35-tools/RESULTS.md)); full served-model and client
qualification remains open. `strict: true` is accepted and ignored, as vLLM
does: arguments are not validated against their schema (M7's constrained
output).

`ToolRequest` owns normalized definitions and their JSON documents. Its neutral
choice is auto, none, required or named, with a parallel-call flag. Every
declared definition reaches the template whatever the choice (as OpenAI and
vLLM render them), so a later turn that changes the choice keeps the
conversation's rendered prefix (and its kept state); sampling enforces the
choice. Under `none` a template with a verified tool format renders the tools
and the sampler refuses a call's opener; without one nothing renders. The
template receives each client function
object as sent (no field the client omitted is printed). Duplicate names and
missing required/named declarations fail before generation; both name lookups
and result association are hash-based, linear in the request. Active names must
round-trip exactly through the selected format: delimiter collisions and
stripped names fail before rendering or native work. They must also be text to
the model's tokenizer: names that are not UTF-8, not NFC under an NFC tokenizer,
or that contain a control token's text are refused (400 `invalid_tool_name`).
JSON envelopes retain escaped names; `none` bypasses these checks. Schemas guide
conversion, not argument validation: `type` (a name or list) and, minimally,
the alternatives of `anyOf`/`oneOf` choose JSON for admitted non-string values;
an unconvertible scalar stays a string.
Implicit tagged values use structured scanning only for a leading container
kind admitted by their property schema. Missing or non-container schemas keep
raw strings raw; an explicit JSON encoding always uses JSON syntax.

`ToolInterpreter` consumes **generated output only**, never rendered prompt
text. It emits owned text, reasoning-begin, reasoning-end and complete-call
events. Output that starts with the format's reasoning opener (Gemma 4's
`<|channel>thought`, `<think>`) opens reasoning the template did not prefill,
as the non-tools path does; anywhere else it is text. A completed
call carries its entire validated JSON argument object in one event, ready for
U5's existing route encoder to serialize as one argument fragment. Failed or
unfinished calls never publish partial arguments. A natural end with an
unfinished call fails; an output-limit end drops that unfinished call. A
required/named request fails at a natural end without a qualifying call; an
output-limit end without one ends the reply by length (no calls, no error).

Each verified template registration in `src/chat/tool_calls.cc` (`ToolCallsForTemplate`)
supplies syntax data: optional
outer wrappers, call delimiters, name position, argument encoding, parameter
boundaries, wrapping-newline policy, explicit string/JSON suffixes where used,
and the reasoning boundary. The interpreter has no family dispatch. JSON
objects, tagged parameters and object notation are generic syntax encodings:
- **Bare JSON object (`JsonToolCalls`, `{"name": ..., "parameters": ...}`):**
  `e10ca381b1ccc5cf9db52e371f3b6651576caee0a630b452e2816b2d404d4b65`
  (`nvidia/Llama-3.3-70B-Instruct-NVFP4@f792b707`) and
  `5816fce10444e03c2e9ee1ef8a4a1ea61ae7e69e438613f3b17b69d0426223a4`
  (`bartowski/Llama-3.2-1B-Instruct-GGUF@067b946c`,
  `unsloth/Llama-3.2-3B-Instruct@006f5dcd`). Only an object at the start of the
  answer (after whitespace) or right after a call is a candidate, as in vLLM
  and llama.cpp; JSON in prose is answer text and is not withheld. In auto mode
  a candidate that is not a call (no name or arguments, or not valid JSON) is
  answer text; required and named modes refuse it. Arguments given as a JSON
  string that holds an object are accepted.
- **Qwen XML tagged parameters (`QwenToolCalls`, `<tool_call>\n<function=NAME>\n<parameter=KEY>`):**
  `a4aee8af…` (`Cloudflare/clef-flash@17f0b0ad`, `ggml-org/Clef-Flash-GGUF@4a192915`),
  `575fb74f…` (`nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4@ff433f54`),
  `58933db7…` (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4@bee75962`),
  `6521afc7…` (`nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB@c6cc2e8f`),
  `853650be…` and `11ea52e1…` (`benthecarman/MiMo-V2.6-Flash-RL-exl3@5ae87b83`),
  `182e77dd…` (`ornith-ai/Ornith-1.5-35B-A3B@10fbf86f`,
  `ornith-ai/Ornith-1.5-35B-A3B-NVFP4@94e431d9`),
  `e84f32a2…` (`TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP@81169a9b`,
  `prism-ml/Bonsai-27B-gguf@f10afb35`, `prism-ml/Ternary-Bonsai-27B-gguf@86e89f34`),
  `f55f5293…` (`ornith-ai/Ornith-1.5-35B-A3B-GGUF@12393612`),
  `c3cf9e34…` (`Mia-AiLab/Qwen3.8-Flash-Next-NVFP4@925d7be6`,
  `Qwen/Qwen3.8-27B-FP8@017b9c7a`, `nvidia/Qwen3.8-27B-NVFP4@482ca0f3`,
  `turboderp/Qwen3.8-27B-exl3@86b95530`, `turboderp/Qwen3.8-Flash-Next-exl3@69e33439`,
  `Cloudflare/clef@2f3de3dd`, `ggml-org/Qwen3.8-27B-GGUF@71bc7b62`,
  `prism-ml/Ternary-Bonsai-2-27B-gguf@b072e1d3`),
  `12827f24…` (`unsloth/Qwen3.8-Flash-Next-GGUF@38bb39ee`,
  `unsloth/Qwen3.8-27B-GGUF@4ca72078`), and
  `5a38bfa0…` (`Qwen/Qwen3-Coder-30B-A3B-Instruct@b2cff646`).
- **Qwen JSON envelope (`QwenJsonToolCalls`, `<tool_call>\n{"name": ..., "arguments": ...}\n</tool_call>`):**
  `45777d2e…` (`Cloudflare/clef-omni@0db1cd26`),
  `cd8e9439…` (`blockblockblock/Qwen2.5-0.5B-Instruct-exl3-4.0bpw@7009334d`,
  `Qwen/Qwen2.5-7B-Instruct@a09a3545`),
  `d5495a1e…` (`Qwen/Qwen2.5-0.5B-Instruct-GGUF@9217f5db`), and
  `a55ee1b1…` (`black-forest-labs/FLUX.2-klein-9B@92196c8e`, `Qwen/Qwen3-8B@b968826d`).
- **DeepSeek DSML (`DsmlToolCalls`, `<｜DSML｜function_calls>\n<｜DSML｜invoke name="…">`):**
  `7d135667…` (`Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-2.9bpw@64ba41b6`),
  `b6f8261e…` and `e643c31f…` (`unsloth/DeepSeek-V4-Flash-0731-GGUF@fbbb5b93`), and
  `87249207…` (`antirez/deepseek-v4-gguf@f71f23d5`).
  The 1214 templates `fdcec095…` (Mia-AiLab DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw
  at `deadcf39`) and `0bafd715…` (Unsloth GGUF) use spaced DSML tags and the shorter `calls` wrapper.
- **Gemma 4 (`GemmaToolCalls`, `<|tool_call>call:NAME{…}<tool_call|>`):**
  `94899c0f…` (`nvidia/Gemma-4-31B-IT-NVFP4@4135a98a`,
  `nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00`),
  `2dfbfc7d…` (`turboderp/gemma-4-26B-A4B-it-exl3@d20a0b40`,
  `turboderp/gemma-4-31b-it-exl3@37c1d76c`),
  `845f1ee4…` (`unsloth/gemma-4-31B-it-GGUF@c1ac76e9`,
  `unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48`, `unsloth/gemma-4-12b-it-GGUF@fc034cff`),
  `241c50d8…` (`unsloth/gemma-4-E4B-it-GGUF@bfc15c38`,
  `unsloth/gemma-4-E2B-it-GGUF@0314792d`),
  `ae53464b…` (`google/gemma-4-31B-it@842da379`, `google/gemma-4-26B-A4B-it@4d7ae498`,
  `google/gemma-4-12B-it@707f0a3b`),
  `0a2c8073…` (`google/gemma-4-E4B-it@ee0ef602`, `google/gemma-4-E2B-it@3e22461f`),
  `6a1015c4…` (`RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic@ed35d7ab`), and
  `603a42db…` (`lmstudio-community/gemma-4-E4B-it-GGUF@99210a71`).
- **GLM key/value tags (`GlmToolCalls`, `<tool_call>NAME\n<arg_key>…</arg_key><arg_value>…</arg_value></tool_call>`):**
  `34d5ee66…` (`nvidia/GLM-5.3-Flash-NVFP4@da920bb0`,
  `TensorFold/GLM-5.3-Flash-MLX-4bit-MTP@76add2a3`),
  `41cff9af…` (`brandonmusic/GLM-5.3-Flash-tr3-4bpw@5ab363a8`),
  `0c4099f3…` (`local-inference-lab/GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD@dec48abd`), and
  `d63ad536…` (`unsloth/GLM-4.7-Flash-GGUF@0d32489e`, `zai-org/GLM-4.7-Flash@7dd20894`).
- **Mistral (`MistralToolCalls`, `[TOOL_CALLS]NAME[ARGS]{…}`):**
  `de56319d…` (`turboderp/Mistral-Small-4-119B-2603-exl3@2a11afcd`,
  `mistralai/Mistral-Small-4-119B-2603-eagle@9a8ea22d`),
  `6480e9ef…` (`nvidia/Mistral-Medium-3.5-128B-NVFP4@b8c66d20`), and
  `a126eea7…` (`unsloth/Mistral-Small-3.2-24B-Instruct-2506@3ed8d341`).
- **Harmony (`HarmonyToolCalls`, `assistant to=functions.NAME<|channel|>commentary json<|message|>{…}<|call|>` and `<|start|>assistant<|channel|>commentary to=functions.NAME<|constrain|>json<|message|>{…}<|call|>`):**
  `a4c9919c…` (`openai/gpt-oss-120b@b5c939de`, `turboderp/gpt-oss-120b-exl3@2afc5709`,
  `ggml-org/gpt-oss-120b-GGUF@238abdd2`, `ggml-org/gpt-oss-20b-GGUF@ef9b12f2`).
  Its role and channel headers between messages (`<|start|>assistant`,
  `<|channel|>final<|message|>`) are `silent_headers`: structure, never answer
  text. The `analysis` channel is reasoning; without tools the chat route runs
  the same interpreter with `tool_choice` none and no sampler (the
  reasoning-only parser, `service_request.cc`), so `reasoning_content` and
  `content` split as with tools (`ToolCallFormat::channel_reasoning`,
  `NoToolsReasoningFormat`).
- **ATEM (`AtemToolCalls`, `<atem:function_calls><atem:invoke name="NAME"><atem:parameter name="KEY">…</atem:parameter></atem:invoke></atem:function_calls>`):**
  `114f55eb…` (`nvidia/Muse-Glimmer-30B-NVFP4@47818374`,
  `turboderp/Muse-Glimmer-30B-exl3@cbe266d6`) and
  `cfc67e5f…` (`meta-models/Muse-Glimmer-30B-GGUF@70bf1b61`).
- **Kimi (`KimiToolCalls`, `<|tool_calls_section_begin|><|tool_call_begin|>functions.NAME:0<|tool_call_argument_begin|>{…}<|tool_call_end|><|tool_calls_section_end|>`):**
  `75e3cd76…` (`moonshotai/Kimi-Linear-48B-A3B-Instruct@e1df551a`) and
  `39e8c195…` (`moonshotai/Kimi-K2-Instruct@fd1984e2`).
- **Inkling 2 Mini (`InklingToolCalls`, `<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{…}}<|end_message|>`):**
  `53a9035f…` (`thinkingmachines/Inkling-2-Mini@ed40e7da`,
  `unsloth/Inkling-2-Mini-GGUF@ea0c79b2`,
  `alesha-pro/Inkling-2-Mini-GSQ-RCO-Uncensored-GGUF@2b15984a`).
  Uses `channel_reasoning` (`<|message_model|><|content_thinking|>…<|end_message|>`
  and `<|message_model|><|content_text|>…<|end_message|>`) and `rescue_stray_calls`
  so stray tool-call markup on no-tools requests is stripped cleanly instead of
  failing the reply (declared-tools `tool_choice: none` still refuses calls).
- **Command-R 7B (`CommandRToolCalls`, `<|START_ACTION|>[{"tool_name":…, "parameters":{…}}, …]<|END_ACTION|>`):**
  `3732db8c…` (`bartowski/c4ai-command-r7b-12-2024-GGUF@bfc7a934`).
  Block-scoped JSON envelope list (`require_block`, `call_separator = ","`) with
  `<|START_THINKING|>`/`<|END_THINKING|>` reasoning and `<|START_RESPONSE|>`/`<|END_RESPONSE|>`
  silent headers.
- **Llama 4 Scout (`Llama4ToolCalls`, `[func_name(param="value"), …]`):**
  `93c6a232…` (`unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF@72a6853f`,
  `unsloth/Llama-4-Scout-17B-16E-Instruct@afd8e498`).
  Pythonic function-call list (`ToolArguments::kPythonicCalls`, `bare_envelope`):
  prose starting with `[` demotes cleanly to answer text in `auto` mode.

An interpreted template with unknown output syntax exposes no grammar.

**One grammar.** The sampler's cursor is a `ToolInterpreter` fed exactly the
bytes the output parser receives (each token decoded by the same stream
decoder: hidden control tokens dropped, ill-formed UTF-8 replaced). Its probe
(`Allows`) runs the parser's own code on a copied cursor over the buffered
bytes plus the candidate, and `CanStop` is `Finish`'s own decision, so the
sampler, the speculative judge and the parser cannot disagree. Object notation
is one byte-stepped grammar used both to check sampled prefixes and to convert
complete calls (strings use the declared quote only; keys are quoted or bare).
The cursor is incremental: probes scan only new bytes, apart from the bounded
name checks and the full call check when a candidate closes a call. Malformed
text between tagged parameters is refused at once. One refusal is left to the
parser: a call that closes but cannot be converted (invalid explicit JSON, a
repeated parameter or key, a second call with parallel calls disabled). Its
body is fixed by then, so masking the closing token could only run a
constrained reply on to its token allowance; the probe allows the close and
the request is refused at once (500 `tool_output_invalid`, the error starting
`the closed tool call is invalid:`).

In unconstrained auto mode no token is refused: only terminals are masked
while a call is open, and the output parser alone judges the reply. Auto with
parallel calls disabled is unconstrained until its first call closes (only a
second call can then be refused, so the grammar masks from there on). `none`
refuses only call openers. Required/named choices mask terminal tokens during
reasoning and force the opening after the declared reasoning end, or
immediately outside reasoning. The forced opener spells the template's own
whitespace around it (`ToolSpellingFor`, read from the template's rendering of
a probe call when the template is chosen): Qwen3.8 forces
`</think>\n\n<tool_call>\n<function=NAME>\n`, as its renderer writes the call,
so the model continues the layout it was trained on and the next turn
re-renders the reply byte for byte. When the template leaves reasoning to the model (the generation
prompt neither opens nor closes it, as Gemma 4's thinking turn), the model may
open reasoning first; the opener is forced after it ends. Every candidate's
decoded bytes pass the same grammar before both sampling and speculative
acceptance; a bare JSON name is checked as a prefix of an allowed name while
it is written. Original native rows are
validated first, so masks cannot hide NaN or positive infinity; negative
infinity remains legal padding. Names are constrained on
subsequent calls too; no argument payload is copied per vocabulary candidate.
Actual stop IDs are also masked while a call is open or a required call has
not completed, with the same check in selection and speculative acceptance.
An ordinary auto-mode answer can still end normally. Exact grammar markers
declared as continued route stops bypass legacy route-only stopping; model/EOS
stops and client stop strings retain their own meaning.
Speculative judging ends at the first accepted natural terminator, before
later verified rows could reopen or reject the already completed tool stream.

**A step costs what it restricts.** A greedy step keeps the device's own
choices and verify verdict wherever no forced span is pending
(`Llm::DeviceChooses`): the host checks each chosen ID with `Allowed` (an
allowed argmax is the masked argmax, so the choice is exact) and accepts it.
A device choice the constraint refuses is made on the host from its own row,
which the runner reads back right after the step (`DecodingPolicy::readback`,
the head logits the device chose from, [engine](engine.md)): a plain step
then chooses from that row as a host step would, and a device verify keeps its
rows up to the refused one and makes that row's choice from it, which ends the
verdict there. Without a readback (a runner that keeps no head rows) only a
step that restricts nothing (`ToolSampling::Identity`: unconstrained, able to
stop, no forced span pending) keeps the device path, and a refused verify row
ends the verdict before it. Forced spans and sampled steps return rows. A
joined wave still takes one result kind: rows for every owner while any
owner's step needs them (per-owner kinds, `Batching::mixed_greedy`, measured
slower for tool-call waves and stay a diagnostic). Where a host step does
restrict, it judges lazily: greedy takes the row's argmax when
`Allowed` passes it; top-k sampling judges the row's leading tokens until it
has the k best allowed ones, all the masked distribution keeps; temperature
alone keeps an allowed draw and redraws a refused one from the masked row by
an independent stream (rejection sampling). A greedy argmax the constraint
refuses takes the first allowed token among the row's leading ones (64, then
256, then 1,024, ranked by logit then the lower ID: exactly the masked row's
argmax), in a plain choice and a speculative verdict alike. Only top-p or
min-p without top-k, and a refused argmax with no allowed token among the
leading 1,024, mask the whole row. A full mask
judges every plain token of a state at once: where the grammar's state treats
all bytes it does not attend to alike (answer text, reasoning, a raw or string
value: `ToolInterpreter::PlainVerdict`), a token made only of such bytes takes
that one verdict without a probe. A name check stops once the name has ended.
While a forced span is owed only tokens starting with its next byte are
probed, and one canonical plan answers for all of its prefix candidates
(`Tokenizer::PlanForcedPrefixes`) instead of one plan each. When the token
after a stable span is the held tail's only candidate, sampling could choose
nothing else: it joins the span as a certain token instead of a sampled step.
[The measurements](experiments/tool-sampling-speed/README.md).

The [canonical span planner](tokenizer.md) finds an exact cover before the selecting token is
published. Forced spans use marked encoding: the format markers' control tokens
are specials, and the client's name between them is always text. A plan cut
by the remaining token allowance publishes the selected token unchanged and
the reply ends by length. Proven stable IDs run with that selecting anchor in one common
causal unit, including ordinary models and target-written drafter state. An
unstable final block remains ordinary target sampling: unchanged selected IDs
advance the held grammar, with no injected unstable IDs or claim of canonical
segmentation under unknown future raw-BPE merges. Verification stops before
accepting a proposal whose cover changes its ID or introduces a certain span;
already public anchors are never replaced. Usage and optional scoring follow
actual published IDs and their real causal rows.

The caller prepays `ToolRequestBytes` for the request. Tool output is funded
as it grows, never from `max_tokens`: `ToolOutputBytes(open)` bounds what the
parser, the sampler's cursor with its speculative copies and one call's
conversion hold for an open call (or held text) of `open` raw bytes, and
serving funds a conservative bound for the next causal unit at a completed
unit boundary, before generation starts. This may reclaim capacity through
the request pool. Token publication stays within that backed grant; refusal
cancels only that request before the unit starts. Unread token-vector capacity
is charged as it grows and remains owned by paused continuations. A request
with `max_tokens` omitted therefore prepays only fixed output state and the
next unit, rather than its entire possible reply. The sink
separately owns and funds retained events after delivery. The parser limits
total raw generated bytes to the token allowance, not an arbitrary call count,
duration or per-call quota. Generated JSON nests at most `api::kMaxJsonDepth`
(64) levels: a deeper value is a request-local refusal (or, for a schema-typed
tagged value, stays its raw string), and no parser or serializer recurses per
level, so no output can exhaust the driver's stack. The streaming scanner keeps its lexical position across fragments and
withholds partial UTF-8 and marker prefixes before emitting text. Bare-envelope
name/argument recognition also retains fixed, copyable metadata: probes of an
unfinished call advance over appended bytes and any held delimiter suffix,
without rescanning its accepted argument prefix. A separate whole-pending projection preserves callback-pause
and ordinary-answer fallback semantics. Argument payloads remain borrowed by
probes; bounded keys and names use the existing JSON checks. `ToolOutputBytes`
funds both cursor snapshots through the actual interpreter size. This removes
whole-prefix rescanning structurally; no measured parser or model speedup is
claimed.

A tool result must follow an assistant message with tool calls (its own
group of results directly after it); a result after a user message, first in
the conversation or after an assistant without calls is refused with 400
before rendering, as OpenAI's API validates history, even where an upstream
template would render it. The frozen upstream fixtures that render such
orphan results (`orphan-tool`, `tool-first`, `tool-after-user`,
`tool-runs-interleaved`, `g3-system-ws`) keep their source bytes and are
asserted as refusals.

Parallel result groups are reordered by IDs into their assistant's call order.
Their text and error flag move together. Missing IDs preserve supplied order,
without inventing a stable association; duplicate or unknown supplied IDs are
an explicit ambiguity/error. The shared conversation adapter resolves supplied IDs first. A complete
missing-ID group can use ordinal order only consistently with those IDs; partial
same-name results resolve the name alone and preserve supplied order. Different
possible names are ambiguous. Gemma renders the resolved name instead of the
source template's empty-ID last match. Verified name-only templates receive
transient, collision-free association keys in both native/probed and interpreted
rendering; original IDs and pinned raw reference fixtures remain unchanged.

Qwen's user-defined markers still tokenize in message content for reference
parity (D-067). No blanket renderer-side marker refusal is introduced: it would
also reject legitimate tool history. Feeding only newly generated output into
the interpreter prevents input markup from being directly classified as calls;
it does not prevent a model from echoing supplied text. Tools remain client-
executed, and this foundation makes no stronger prompt-isolation claim.

The malformed-call cases follow the pinned Flare assessment: closed malformed
calls fail, optional Qwen outer tags are tolerated, the next parameter/call
boundary can close an unclosed parameter, and exactly one wrapping newline is
trimmed at each side where declared. A call whose last parameter is never
closed ends at the first `</invoke>` alias inside that value when the output
ends there (a natural end is then allowed); a value closed later keeps the
alias as its text. Unknown names survive auto mode. See
[Flare's pinned API semantics](https://github.com/NVIDIA/flare-local-inference/blob/e7b8c016474f3b58d390910a7368f58a792b4744/docs/api.md#conversation-and-tool-semantics)
and [the project assessment](flare-assessment.md#5-tool-calls-and-the-messages-profile).
No upstream parser implementation is copied; the shared interpreter implements
the format descriptions above.

Qwen's declaration also accepts `<parameter name="…">` headers and an
`</invoke>` call close at structural boundaries, alongside the canonical
rendered `<parameter=…>` and `</function>` spellings. These aliases are read
only before a parameter or after an explicit `</parameter>`; their text inside
an open raw value remains literal, and quoted JSON stays opaque. Undeclared
boundaries and malformed closed arguments still fail. A native mixed-encoding
Mia artifact (`7175c03c…`) produced this unambiguous alternate spelling in its
first named-tool diagnostic. The original request failed with an incomplete
call at natural completion; recovered persisted history identified the variant.
The parser and terminal fixes pass deterministic controls and a fresh plain
native named-tool/result transaction on the same weights. The original sampled
MTP attempt stopped at target/drafter architecture admission before inference;
its failed startup and **NOTRUN** inference controls remain recorded in
[the diagnostic results](experiments/m35-tools/RESULTS.md). After the canonical
mapping-identity repair, fresh separate sampled-MTP required-tool and named-tool
transactions pass with actual drafting, marker reads and streamed follow-ups;
see the [qualification evidence](experiments/m35-generic-import/original-parity.md#drafter-source-alias-admission-repair).
These two representative cells do not establish broad speculative tool coverage
or close qualification across the remaining aliases and template grammars.

## Route ownership and response contract

Modern `tools`/`tool_choice` and legacy `functions`/`function_call` normalize to
one owned request. Assistant history with a valid nonempty modern or legacy
call may omit content, with the same absence of text as explicit null. Ordinary
messages still require content. Contradictory forms fail; `none` remains harmless on templates
without a verified output grammar. Generated calls emit modern `tool_calls` in
both response modes, with stable request-owned IDs and one validated argument
fragment per call. Clients execute tools. Result messages return through the
same shared conversation adapter used by native and interpreted rendering.

A tool request that names no tools with `auto` (`tools: []`) is a request
without tools. Non-streaming replies with calls and no text send
`content: null`. Interpreted templates receive a tool result's `name` when
the client sent one (a legacy function result), as transformers does; native
renderers resolve the name they need from the association.

An accepted-and-paused output callback retains the parser's unread input tail
and token batch. Serial yield and cooperative pause transfer the same paid
output state; neither replays an accepted call nor prematurely finishes a
partial call. Payments follow request definitions, parser/cursor snapshots,
canonical planning, unread output and serialized escaping through retirement.
Explicit stop strings match contiguous answer segments, excluding reasoning and
arguments, and cannot join a partial match across a call. Natural completion
with calls uses `tool_calls`; token exhaustion retains `length` and drops a
truncated final call. Required/named mode still refuses if no call completed.
Any refusal by the request's tool grammar (an empty constrained candidate set,
a token or forced span outside the grammar) fails that request alone after
native retirement, on the serial path as in a cohort (500
`tool_output_invalid`); it is not evidence that the model's execution failed.
When the exchange itself ends the reply (the client gone, a deadline, the
runtime stopping), the reply carries the exchange's own status, not a tool
error.
