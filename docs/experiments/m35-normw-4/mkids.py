#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""NORMW-2: the runtime's own tokenization of the M3 reference corpus, for a family whose IDs no
archive holds (Llama 3.3). Run under `native.py serve` (LLMP_BASE, LLMP_MODEL):

    mkids.py --corpus FILE --out DIR

Each 8,000-character piece of the corpus's head goes to /v1/completions as a literal prompt with
echo and max_tokens 0 (tokenize_native.py's method); the IDs concatenate to DIR/ids.i32 (little-endian
int32, no BOS) and the first 1,024 become DIR/ids-short.json for tools/reference/logits.py prompts."""
import argparse, json, os, pathlib, struct, urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def native_ids(base, model, text):
    body = {"model": model, "prompt": text, "max_tokens": 0, "echo": True, "logprobs": 0,
            "add_special_tokens": False, "return_tokens_as_token_ids": True}
    req = urllib.request.Request(base + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with OPENER.open(req, timeout=300) as r:
        reply = json.loads(r.read())
    return [int(t.removeprefix("token_id:")) for t in reply["choices"][0]["logprobs"]["tokens"]]

p = argparse.ArgumentParser()
p.add_argument("--corpus", type=pathlib.Path, required=True)
p.add_argument("--out", type=pathlib.Path, required=True)
p.add_argument("--pieces", type=int, default=8)
a = p.parse_args()
text = a.corpus.read_text(encoding="utf-8", errors="replace")
base, model = os.environ["LLMP_BASE"], os.environ["LLMP_MODEL"]
ids, pos = [], 0
for _ in range(a.pieces):
    end = min(len(text), pos + 8000)
    nl = text.rfind("\n", pos, end)
    if nl > pos and end < len(text):
        end = nl + 1
    ids += native_ids(base, model, text[pos:end])
    pos = end
a.out.mkdir(parents=True, exist_ok=True)
(a.out / "ids.i32").write_bytes(struct.pack(f"<{len(ids)}i", *ids))
(a.out / "ids-short.json").write_text(json.dumps({"short": ids[:1024]}))
print("ids", len(ids), "max", max(ids))
