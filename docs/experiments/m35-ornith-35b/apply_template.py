#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""llama.cpp's rendering of the GGUF's chat template against the Qwen3.8 fixture (README.md).

    apply_template.py --base URL --fixture tests/unit/data/chat/qwen3.8.json --out FILE

The GGUF's `tokenizer.chat_template` is byte-identical to the template the
fixture pins (SHA-256 c3cf9e34...), whose texts and IDs transformers rendered
and which `chat_test`'s Qwen38.MatchesItsTemplateOnEveryFixture holds the
native renderer to. Here llama-server (`--jinja`, the pinned image) renders
each case through `/apply-template` (messages, tools, the case's options as
`chat_template_kwargs`) and tokenizes the result through `/tokenize`
(special tokens parsed); both are compared with the fixture's text and IDs.
Error cases are skipped (the fixture records transformers' refusal).
"""
import argparse
import json
import pathlib
import sys
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(base, path, body):
    request = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=120) as response:
        return json.loads(response.read())


def openai_messages(messages):
    """The fixture's messages in the OpenAI wire form llama-server takes: tool-call arguments
    as JSON text (transformers took them as objects)."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for call in m["tool_calls"]:
                call = json.loads(json.dumps(call))
                fn = call.get("function", call)
                if not isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.dumps(fn.get("arguments", {}), ensure_ascii=False)
                calls.append(call if "function" in call else {"type": "function", "function": fn})
            m["tool_calls"] = calls
        out.append(m)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--fixture", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    args = p.parse_args()
    fixture = json.loads(args.fixture.read_text())
    rows, failed = [], 0
    for case in fixture["cases"]:
        if "error" in case:
            rows.append({"name": case["name"], "skipped": "error case"})
            continue
        body = {"messages": openai_messages(case["messages"]),
                "add_generation_prompt": case.get("add_generation_prompt", True)}
        if case.get("tools"):
            body["tools"] = case["tools"]
        if case.get("options"):
            body["chat_template_kwargs"] = case["options"]
        try:
            text = post(args.base, "/apply-template", body)["prompt"]
            ids = post(args.base, "/tokenize", {"content": text, "add_special": False,
                                                 "parse_special": True})["tokens"]
        except Exception as error:  # noqa: BLE001 - recorded per case
            rows.append({"name": case["name"], "error": str(error)})
            failed += 1
            continue
        same_text, same_ids = text == case["text"], ids == case["hf_ids"]
        failed += not (same_text and same_ids)
        row = {"name": case["name"], "text_equal": same_text, "ids_equal": same_ids}
        if not same_text:
            at = next((i for i, (a, b) in enumerate(zip(text, case["text"])) if a != b),
                      min(len(text), len(case["text"])))
            row["first_difference"] = at
            row["llama"] = text[max(0, at - 40):at + 80]
            row["fixture"] = case["text"][max(0, at - 40):at + 80]
        rows.append(row)
        print(json.dumps(row), flush=True)
    result = {"fixture": str(args.fixture), "template_sha256": fixture["template_sha256"],
              "cases": rows, "failed": failed}
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"failed {failed} of {sum('skipped' not in r for r in rows)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
