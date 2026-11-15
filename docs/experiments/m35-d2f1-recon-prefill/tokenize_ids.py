#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""The runtime's own token IDs of the first N characters of the corpus, written as int32 LE.

    tokenize_ids.py --corpus TEXT --chars N --out IDS.i32

Run under `native.py serve` (LLMP_BASE, LLMP_MODEL): a literal completion with echo and no
special tokens, as ../m35-muse-glimmer-30b/tokenize_corpus.py sends it.
"""
import argparse
import json
import os
import pathlib
import struct
import urllib.request

p = argparse.ArgumentParser()
p.add_argument("--corpus", type=pathlib.Path, required=True)
p.add_argument("--chars", type=int, default=100000)
p.add_argument("--out", type=pathlib.Path, required=True)
a = p.parse_args()
text = a.corpus.read_text(encoding="utf-8")[:a.chars]
body = {"model": os.environ["LLMP_MODEL"], "prompt": text, "max_tokens": 0, "echo": True,
        "logprobs": 0, "add_special_tokens": False, "return_tokens_as_token_ids": True}
request = urllib.request.Request(os.environ["LLMP_BASE"] + "/v1/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open(request, timeout=1800) as response:
    reply = json.loads(response.read())
ids = [int(t.removeprefix("token_id:")) for t in reply["choices"][0]["logprobs"]["tokens"]]
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_bytes(struct.pack(f"<{len(ids)}i", *ids))
print(len(ids), "ids")
