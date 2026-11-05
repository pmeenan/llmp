#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""The chat route on the served GLM-4.7-Flash (README.md section 8): one plain turn, one
turn with tools, one multi-turn with a tool result, each greedy, run against llmp-runtime
(LLMP_BASE, LLMP_MODEL). Prints content, reasoning (the response's field name), tool_calls and finish_reason;
exits 1 if a turn finishes without text or a tool call, or the tool turn calls no tool."""
import argparse
import json
import os
import sys
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                    "unit": {"type": "string", "enum": ["c", "f"]}},
                   "required": ["city"]}}}]


def chat(messages, **extra):
    body = {"model": os.environ["LLMP_MODEL"], "messages": messages, "temperature": 0,
            "max_tokens": 1024, **extra}
    request = urllib.request.Request(os.environ["LLMP_BASE"] + "/v1/chat/completions",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=600) as response:
        return json.loads(response.read())


def raw(prompt, n=400):
    body = {"model": os.environ["LLMP_MODEL"], "prompt": prompt, "max_tokens": n, "temperature": 0,
            "add_special_tokens": False}
    request = urllib.request.Request(os.environ["LLMP_BASE"] + "/v1/completions",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=600) as response:
        return json.loads(response.read())["choices"][0]["text"]


def stream(messages):
    body = {"model": os.environ["LLMP_MODEL"], "messages": messages, "temperature": 0,
            "max_tokens": 1024, "stream": True}
    request = urllib.request.Request(os.environ["LLMP_BASE"] + "/v1/chat/completions",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    fields = {"reasoning": "", "content": ""}
    with OPENER.open(request, timeout=600) as response:
        for line in response:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            delta = json.loads(line[5:])["choices"][0]["delta"]
            for k in fields:
                fields[k] += delta.get(k) or ""
    return fields


def show(name, reply):
    choice = reply["choices"][0]
    message = choice["message"]
    print(json.dumps({"turn": name, "finish_reason": choice["finish_reason"],
                      "content": message.get("content"),
                      "reasoning": message.get("reasoning"),
                      "reasoning_content": message.get("reasoning_content"),
                      "tool_calls": message.get("tool_calls"), "usage": reply.get("usage")},
                     indent=1, ensure_ascii=False), flush=True)
    return choice


def main():
    argparse.ArgumentParser().parse_args()
    bad = 0
    prompt = "[gMASK]<sop><|user|>What is 17 times 23? Answer briefly.<|assistant|><think>"
    print(json.dumps({"turn": "raw-completion-after-<think>", "text": raw(prompt)}, indent=1,
                     ensure_ascii=False), flush=True)
    print(json.dumps({"turn": "stream", **stream([{"role": "user", "content":
                      "What is 17 times 23? Answer briefly."}])}, indent=1, ensure_ascii=False),
          flush=True)
    plain = show("plain", chat([{"role": "user", "content": "What is 17 times 23? Answer briefly."}]))
    bad += not (plain["message"].get("content") and plain["message"].get("reasoning"))
    tools = show("tools", chat([{"role": "user", "content": "What's the weather in Paris in celsius?"}],
                               tools=TOOLS))
    calls = tools["message"].get("tool_calls") or []
    bad += not calls
    if calls:
        history = [{"role": "user", "content": "What's the weather in Paris in celsius?"},
                   {"role": "assistant", "content": None, "tool_calls": calls},
                   {"role": "tool", "tool_call_id": calls[0]["id"], "content": "18 C, cloudy"}]
        final = show("tool-result", chat(history, tools=TOOLS))
        bad += not final["message"].get("content")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
