#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""transformers' rendering of a chat template over the Qwen3.8 fixture's conversations.

    render_fixture.py --template T.jinja --tokenizer DIR --base qwen3.8.json --out FIXTURE.json

Run in llmp-hf-reference, offline. Every case of --base that the template can express is rendered
with tokenizer.apply_chat_template(chat_template=<the file's text>), the case's tools,
add_generation_prompt and enable_thinking option (an option the template does not read, such as
reasoning_effort, is dropped with its case), the text tokenized with the tokenizer
(add_special_tokens off). A case the template rejects is kept as an `error` case with transformers'
message. Two extra cases carry two leading system messages (this family's GGUF template merges
them). The result has the base fixture's shape (tests/unit/data/chat/*.json).
"""
import argparse
import copy
import hashlib
import json
import pathlib

import jinja2
import transformers


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--template", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--compare-template", help="a second template (the checkpoint's own): prints "
                   "on how many cases its transformers rendering equals the first's")
    a = p.parse_args()
    text = pathlib.Path(a.template).read_text()
    tokenizer = transformers.AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    base = json.loads(pathlib.Path(a.base).read_text())
    cases = [c for c in base["cases"]
             if not set(c.get("options", {})) - {"enable_thinking"} and "reference_error" not in c]
    extra = copy.deepcopy([c for c in base["cases"] if c["name"] in ("system-user", "multi-turn")])
    for c in extra:
        c["name"] = c["name"] + "-two-systems"
        c["messages"] = [{"role": "system", "content": "First instruction."},
                         {"role": "system", "content": "  Second instruction.  "}] + \
            [m for m in c["messages"] if m["role"] != "system"]
    out = []
    for c in cases + extra:
        c = {k: v for k, v in c.items() if k not in ("text", "hf_ids", "error", "reference_error")}
        kwargs = dict(c.get("options", {}))
        if "tools" in c:
            kwargs["tools"] = c["tools"]
        messages = copy.deepcopy(c["messages"])
        for m in messages:
            for call in m.get("tool_calls", []):
                if "function" not in call:
                    call.setdefault("type", "function")
        try:
            rendered = tokenizer.apply_chat_template(
                messages, chat_template=text, tokenize=False,
                add_generation_prompt=c.get("add_generation_prompt", True), **kwargs)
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
            kwargs = dict(c.get("options", {}))
            if "tools" in c:
                kwargs["tools"] = c["tools"]
            try:
                again = tokenizer.apply_chat_template(
                    copy.deepcopy(c["messages"]), chat_template=other, tokenize=False,
                    add_generation_prompt=c.get("add_generation_prompt", True), **kwargs)
            except jinja2.exceptions.TemplateError as e:
                differ.append(c["name"] + " (error: " + str(e) + ")")
                continue
            if again == c["text"]:
                same += 1
            else:
                differ.append(c["name"])
        print(f"equal on {same} of {same + len(differ)} cases; differ: {differ}")
    doc = {"template": "ornith-1.5-gguf",
           "template_sha256": hashlib.sha256(text.encode()).hexdigest(),
           "renderer": f"transformers {transformers.__version__} apply_chat_template",
           "tokenizer_config": "ornith-ai/Ornith-1.5-35B-A3B@10fbf86f",
           "cases": out}
    pathlib.Path(a.out).write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    print(len(out), "cases,", sum("error" in c for c in out), "errors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
