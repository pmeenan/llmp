#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""The OpenAI Python SDK, unmodified, sending chat images to a vision model.

Pointed at the server by OPENAI_BASE_URL (the SDK's own setting) with a
placeholder key; sends one user message of text and two images as OpenAI
`image_url` parts (base64 data URLs, as clients send local files), greedy,
non-streamed and then streamed, and a text-only request to the same model.
Checks that each answer is non-empty, that the streamed answer equals the
non-streamed one, that the usage counts each image's rows (the prompt is
larger than its text by at least `ROWS` tokens an image). Prints the
answers and usage as JSON. Usage (openai >= 1.0 installed):

  OPENAI_BASE_URL=http://HOST:PORT/v1 openai_vision_check.py MODEL ROWS IMAGE IMAGE
"""
import base64
import json
import mimetypes
import os
import sys

import openai


def data_url(path):
    kind = mimetypes.guess_type(path)[0] or "image/png"
    with open(path, "rb") as f:
        return f"data:{kind};base64,{base64.b64encode(f.read()).decode()}"


def main() -> int:
    model, rows, first, second = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    os.environ.setdefault("OPENAI_API_KEY", "unused")
    client = openai.OpenAI(max_retries=0, timeout=600)
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": "Here are two pictures.\n"},
            {"type": "image_url", "image_url": {"url": data_url(first)}},
            {"type": "text", "text": "\n"},
            {"type": "image_url", "image_url": {"url": data_url(second)}},
            {"type": "text", "text": "\nDescribe each one briefly."},
        ],
    }]
    plain = client.chat.completions.create(model=model, messages=messages, temperature=0,
                                           max_tokens=48)
    answer = plain.choices[0].message.content
    assert answer, plain
    stream = client.chat.completions.create(model=model, messages=messages, temperature=0,
                                            max_tokens=48, stream=True,
                                            stream_options={"include_usage": True})
    streamed, usage = "", None
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            streamed += chunk.choices[0].delta.content
        if chunk.usage is not None:
            usage = chunk.usage
    assert streamed == answer, (streamed, answer)
    text_only = client.chat.completions.create(
        model=model, temperature=0, max_tokens=24,
        messages=[{"role": "user", "content": "Here are two pictures.\n\nDescribe each one briefly."}])
    assert text_only.choices[0].message.content
    # Each image's rows are prompt tokens.
    assert plain.usage.prompt_tokens >= text_only.usage.prompt_tokens + 2 * rows, (
        plain.usage, text_only.usage)
    assert usage is not None and usage.prompt_tokens == plain.usage.prompt_tokens
    print(json.dumps({
        "sdk": openai.__version__,
        "answer": answer,
        "finish_reason": plain.choices[0].finish_reason,
        "usage": plain.usage.model_dump(mode="json"),
        "streamed_equal": True,
        "text_only": text_only.choices[0].message.content,
        "text_only_usage": text_only.usage.model_dump(mode="json"),
    }, sort_keys=True, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
