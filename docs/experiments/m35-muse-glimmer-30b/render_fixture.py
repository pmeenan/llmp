#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""transformers' rendering of Muse Glimmer's chat templates over a set of conversations.

    render_fixture.py --template T.jinja --tokenizer DIR --base qwen3.8.json --out FIXTURE.json \
        [--compare-template OTHER.jinja]

Run in llmp-hf-reference, offline. The conversations are the Qwen3.8 fixture's (those with no options) plus Muse's own
(`extra_cases`): a system prompt that carries the reasoning directive itself,
`reasoning_content`, tool rounds, consecutive same-role messages (the `<|eom|>` ending). Only
what the chat route's Conversation can carry is rendered. A conversation without a system
message renders the current date (`strftime_now`) unless the case passes `current_date`, so those
cases pin it (the native test supplies the same date as its clock). A case the template rejects is kept as an `error` case with transformers' message.
With --compare-template, prints on how many cases a second template (the checkpoint's own) renders
the same text.
"""
import argparse
import copy
import hashlib
import json
import pathlib

import jinja2
import transformers

DATE = {"current_date": "2026-11-04"}

TOOLS = [
    {"type": "function", "function": {
        "name": "files.read", "description": "Read a file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                       "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "web.search", "description": "Search the web.",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"},
                                                        "n": {"type": "integer"}}}}},
]


def call(name, args):
    """A tool call in the base fixture's flat form (what the chat route's Conversation holds)."""
    return {"name": name, "arguments": args}


def extra_cases():
    """Muse's own conversations, only those the chat route's Conversation can express: it has no
    chat_template_kwargs (reasoning_strength, knowledge_cutoff, tool_namespace_descriptions stay at
    the template's defaults), no assistant recipient or end_turn and no content parts."""
    u = {"role": "user", "content": "Hello there"}
    s = {"role": "system", "content": "Be brief."}
    return [
        {"name": "muse-system-has-directive",
         "messages": [{"role": "system", "content": "Be brief. Reasoning strength: low."}, u]},
        {"name": "muse-system-has-effort-directive",
         "messages": [{"role": "system", "content": "Be brief. Reasoning Effort: medium."}, u]},
        {"name": "muse-reasoning-content", "messages": [
            s, u, {"role": "assistant", "content": "Hi!", "reasoning_content": "Greet the user."},
            {"role": "user", "content": "And?"}]},
        {"name": "muse-tool-round", "messages": [
            s, u,
            {"role": "assistant", "content": None, "reasoning_content": "Need the file.",
             "tool_calls": [call("files.read", {"path": "/etc/hosts"})]},
            {"role": "tool", "content": "127.0.0.1 localhost"},
            {"role": "assistant", "content": "It maps localhost."}],
         "tools": TOOLS, "add_generation_prompt": False},
        {"name": "muse-two-calls", "messages": [
            s, u,
            {"role": "assistant", "content": None, "tool_calls": [
                call("web.search", {"q": "llama", "n": 3}),
                call("files.read", {"path": "x"})]},
            {"role": "tool", "content": "r1"}, {"role": "tool", "content": "r2"}],
         "tools": TOOLS},
        {"name": "muse-argument-kinds", "messages": [
            s, u,
            {"role": "assistant", "content": None, "tool_calls": [
                call("files.read", {"path": "p", "flag": True, "off": False, "none": None,
                                    "obj": {"k": [1, 2]}, "list": ["a", "b"], "num": 2.5})]}],
         "tools": TOOLS, "add_generation_prompt": False},
        {"name": "muse-consecutive-assistant", "messages": [
            s, u, {"role": "assistant", "content": "Part one."},
            {"role": "assistant", "content": "Part two."}, {"role": "user", "content": "ok"}]},
        {"name": "muse-two-systems", "messages": [
            {"role": "system", "content": "First."}, {"role": "system", "content": "Second."}, u]},
    ]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--template", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name", default="muse-glimmer-gguf")
    p.add_argument("--compare-template")
    a = p.parse_args()
    text = pathlib.Path(a.template).read_text()
    tokenizer = transformers.AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    base = json.loads(pathlib.Path(a.base).read_text())
    cases = [c for c in base["cases"]
             if not set(c.get("options", {})) and "reference_error" not in c]
    for c in cases:
        if not any(m["role"] == "system" for m in c["messages"]):
            c["options"] = dict(DATE)
    extra = extra_cases()
    for c in extra:
        if not any(m["role"] == "system" for m in c["messages"]):
            c["options"] = dict(DATE)
    cases += extra

    def render(template, c):
        kwargs = dict(c.get("options", {}))
        if "tools" in c:
            kwargs["tools"] = c["tools"]
        messages = copy.deepcopy(c["messages"])
        for m in messages:
            for tc in m.get("tool_calls", []):
                tc.setdefault("type", "function")
                if "function" not in tc:  # the fixture's flat {name, arguments} form
                    tc["function"] = {"name": tc.pop("name"), "arguments": tc.pop("arguments")}
        return tokenizer.apply_chat_template(
            messages, chat_template=template, tokenize=False,
            add_generation_prompt=c.get("add_generation_prompt", True), **kwargs)

    out = []
    for c in cases:
        c = {k: v for k, v in c.items() if k not in ("text", "hf_ids", "error", "reference_error")}
        try:
            rendered = render(text, c)
        except jinja2.exceptions.TemplateError as e:
            c["error"] = "invalid"
            c["reference_error"] = f"{type(e).__name__}: {e}"
            out.append(c)
            continue
        c["text"] = rendered
        c["hf_ids"] = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        out.append(c)
    if a.compare_template:
        other = pathlib.Path(a.compare_template).read_text()
        print("second template sha256", hashlib.sha256(other.encode()).hexdigest())
        same, differ = 0, []
        for c in out:
            if "text" not in c:
                continue
            try:
                again = render(other, c)
            except jinja2.exceptions.TemplateError as e:
                differ.append(c["name"] + " (error: " + str(e) + ")")
                continue
            if again == c["text"]:
                same += 1
            else:
                differ.append(c["name"])
        print(f"equal on {same} of {same + len(differ)} cases; differ: {differ}")
    doc = {"template": a.name,
           "template_sha256": hashlib.sha256(text.encode()).hexdigest(),
           "renderer": f"transformers {transformers.__version__} apply_chat_template",
           "tokenizer_config": "nvidia/Muse-Glimmer-30B-NVFP4@47818374",
           "cases": out}
    pathlib.Path(a.out).write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    print(len(out), "cases,", sum("error" in c for c in out), "errors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
