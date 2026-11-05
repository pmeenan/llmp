#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""llmp-runtime's tokenization of the Q-gate corpus against llama.cpp's IDs (README.md section 8).

    tokenize_corpus.py --corpus TEXT --ids IDS.i32 --chars N --out FILE

Run under `native.py serve` (LLMP_BASE, LLMP_MODEL). The first N characters of the corpus are
sent as a literal completion with echo (`add_special_tokens` false); the echoed IDs are compared
with the first IDs of the GGUF tokenizer's tokenization of the whole corpus (ids.i32), all but
the last 16 (the cut can change the tokens at the end).
"""
import argparse
import json
import os
import pathlib
import struct
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", type=pathlib.Path, required=True)
    p.add_argument("--ids", type=pathlib.Path, required=True)
    p.add_argument("--chars", type=int, default=12000)
    p.add_argument("--out", type=pathlib.Path, required=True)
    a = p.parse_args()
    text = a.corpus.read_text(encoding="utf-8")[:a.chars]
    raw = a.ids.read_bytes()
    want = list(struct.unpack(f"<{len(raw) // 4}i", raw))
    body = {"model": os.environ["LLMP_MODEL"], "prompt": text, "max_tokens": 0, "echo": True,
            "logprobs": 0, "add_special_tokens": False, "return_tokens_as_token_ids": True}
    request = urllib.request.Request(os.environ["LLMP_BASE"] + "/v1/completions",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=300) as response:
        reply = json.loads(response.read())
    got = [int(t.removeprefix("token_id:")) for t in reply["choices"][0]["logprobs"]["tokens"]]
    n = len(got) - 16
    first = next((i for i in range(n) if got[i] != want[i]), None)
    result = {"chars": len(text), "native_tokens": len(got), "compared": n,
              "equal": first is None, "first_difference": first,
              "native_at": got[first - 2:first + 3] if first is not None else None,
              "llama_at": want[first - 2:first + 3] if first is not None else None}
    a.out.write_text(json.dumps(result, indent=1) + "\n")
    print(result)
    raise SystemExit(0 if first is None else 1)


if __name__ == "__main__":
    main()
