#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Prompt IDs for the MLA-MHA speed cells (README.md): the M3 reference corpus
tokenized by the served model's own tokenizer.

    ids.py --corpus TEXT --count N --out IDS.i32

Run under ../m35-qwen38-27b/native.py serve (LLMP_BASE): the corpus is cut
into 8,000-character pieces, each sent as a literal completion with echo,
`max_tokens` 0 and `return_tokens_as_token_ids`; the echoed IDs are
concatenated until N, little-endian int32.
"""
import argparse
import json
import os
import pathlib
import struct
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def ids_of(base, model, text):
    body = {"model": model, "prompt": text, "max_tokens": 0, "echo": True, "logprobs": 0,
            "add_special_tokens": False, "return_tokens_as_token_ids": True}
    request = urllib.request.Request(base + "/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=600) as response:
        reply = json.loads(response.read())
    return [int(t.removeprefix("token_id:")) for t in reply["choices"][0]["logprobs"]["tokens"]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", type=pathlib.Path, required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--model", required=True)
    args = p.parse_args()
    text = args.corpus.read_text(encoding="utf-8")
    ids = []
    for at in range(0, len(text), 8000):
        if len(ids) >= args.count:
            break
        ids += ids_of(os.environ["LLMP_BASE"], args.model, text[at:at + 8000])
    if len(ids) < args.count:
        raise SystemExit(f"the corpus holds {len(ids)} IDs, fewer than {args.count}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(struct.pack(f"<{args.count}i", *ids[:args.count]))


if __name__ == "__main__":
    main()
