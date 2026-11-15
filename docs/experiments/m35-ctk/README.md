<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# CTK: `chat_template_kwargs` on the chat route (M3.5)

**What it does.** `POST /v1/chat/completions` accepts vLLM's
`chat_template_kwargs`; `[models.<name>] chat_template_kwargs` (a JSON object
as text) supplies defaults a request's entries override by name. Each name must be a
top-level variable the model's chat template reads
(`jinja::Template::ReadVariables`, `src/chat/jinja_vars.cc`), else the request is a
400 naming it. The types of `enable_thinking`, `thinking`, `preserve_thinking`
(booleans) and `reasoning_effort` (one of the efforts, then the model's own probe)
are checked at parse, and `messages`, `tools`, `documents`, `add_generation_prompt`,
`bos_token`, `eos_token` are refused. The four typed options set the conversation's
fields the native renderers read; any other name is passed to the template as sent,
and a conversation with any renders through the interpreter from the template's own
text. The literal completions route refuses the field; the Messages route has no such
field. The canonical Muse template is the one each artifact keeps (GGUF's
`cfc67e5f…` or the checkpoint's `114f55eb…`; owner, 2026-11-12): both render the same
kwargs (below) and neither is preferred.

**Gate** (rule 11: an independent reference, text and token IDs). Golden
[`golden/chat_template_kwargs_golden.json`](golden/) (600 cases) from
`tools/reference/chat_kwargs_golden.sh` (transformers 5.22.1 `apply_chat_template`
in `llmp-hf-reference:20261103`, the archived tokenizers of the Qwen3.8 NVFP4, Gemma 4
26B-A4B-it, Muse Glimmer NVFP4, Ornith 1.5 and DeepSeek V4.1 EXL3 repos; no weights).
12 templates x each kwarg value the template distinguishes (Qwen3.8: enable_thinking,
reasoning_effort low/medium/high/xhigh/max, preserve_thinking and combinations;
DeepSeek V4: thinking, enable_thinking, effort low/high/max and a disagreeing
pair; Gemma 4: enable_thinking, preserve_thinking; Ornith: enable_thinking; Muse:
reasoning_strength, knowledge_cutoff, current_date, tool_namespace_descriptions) x
8 corpus conversations. `chat_kwargs_golden_test` renders each case through
`ChatTemplate::Render` after `ApplyTemplateKwargs` and requires equal text, equal
token IDs (the native tokenizer on the same `tokenizer.json`), and, where the
reference's template raises, a refusal (`Rule::kInvalid`). Bound: exact equality;
there is no tolerance. `chat_kwargs_test` covers the unit rules (scopes, types,
unread names, request over default, the disagreeing pair).
