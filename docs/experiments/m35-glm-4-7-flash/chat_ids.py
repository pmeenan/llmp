#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Token IDs of the GLM chat golden's rendered texts: llama.cpp's against llmp-runtime's (README.md).

    chat_ids.py llama --base URL --golden golden/glm_chat_golden.json [--corpus FILE] --out FILE
    chat_ids.py native --golden golden/glm_chat_golden.json [--corpus FILE] --llama FILE --out FILE
                                                                       (LLMP_BASE, LLMP_MODEL)

`llama` sends each rendered text (transformers' rendering, which the native
renderer reproduces: GlmChat.TemplateRendersAsTransformersDoesThroughTheInterpreter)
to llama-server's /tokenize with special tokens parsed; `native` sends it to
llmp-runtime as a literal completion with echo and max_tokens 0, so the echoed
rows are the runtime's IDs for that text. The native IDs must equal llama.cpp's.
"""
import argparse
import json
import os
import pathlib
import sys
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(base, path, body):
    request = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=300) as response:
        return json.loads(response.read())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["llama", "native"])
    p.add_argument("--base")
    p.add_argument("--golden", type=pathlib.Path, required=True)
    p.add_argument("--llama", type=pathlib.Path)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--corpus", type=pathlib.Path,
                   help="also the corpus, in segments of about 4,000 characters")
    args = p.parse_args()
    cases = [c for c in json.loads(args.golden.read_text())["cases"] if "text" in c]
    if args.corpus:
        text, at = args.corpus.read_text(), 0
        while at < len(text):
            end = min(len(text), at + 4000)
            if end < len(text):
                cut = text.rfind("\n", at + 2000, end)
                end = cut + 1 if cut > 0 else end
            cases.append({"name": f"corpus@{at}", "text": text[at:end]})
            at = end
    rows = []
    if args.mode == "llama":
        for c in cases:
            ids = post(args.base, "/tokenize", {"content": c["text"], "add_special": False,
                                                 "parse_special": not c["name"].startswith("corpus@")})["tokens"]
            rows.append({"name": c["name"], "ids": ids})
        args.out.write_text(json.dumps({"cases": rows}))
        print(f"llama.cpp tokenized {len(rows)} texts")
        return 0
    base, model = os.environ["LLMP_BASE"], os.environ["LLMP_MODEL"]
    llama = {r["name"]: r["ids"] for r in json.loads(args.llama.read_text())["cases"]}
    differ = 0
    for c in cases:
        body = {"model": model, "prompt": c["text"], "max_tokens": 0, "echo": True, "logprobs": 0,
                "add_special_tokens": False, "return_tokens_as_token_ids": True}
        reply = post(base, "/v1/completions", body)
        ids = [int(t.removeprefix("token_id:")) for t in reply["choices"][0]["logprobs"]["tokens"]]
        same = ids == llama[c["name"]]
        differ += not same
        row = {"name": c["name"], "native_equals_llama": same, "tokens": len(ids)}
        if not same:
            ref = llama[c["name"]]
            at = next((i for i, (a, b) in enumerate(zip(ids, ref)) if a != b), min(len(ids), len(ref)))
            row.update(first_difference=at, native=ids[max(0, at - 3):at + 6],
                       llama=ref[max(0, at - 3):at + 6])
        rows.append(row)
        if not row["name"].startswith("corpus@") or not same:
            print(json.dumps(row), flush=True)
    args.out.write_text(json.dumps({"cases": rows, "differ": differ}, indent=1))
    print(f"{len(rows) - differ}/{len(rows)} texts tokenize as llama.cpp does "
          f"({sum('corpus@' in r['name'] for r in rows)} of them corpus segments)")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
