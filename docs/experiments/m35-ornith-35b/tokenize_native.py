#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""llmp-runtime's tokenization of the Qwen3.8 fixture's rendered texts (README.md).

    tokenize_native.py --fixture tests/unit/data/chat/qwen3.8.json --llama APPLY.json --out FILE

Run under `native.py serve` (LLMP_BASE, LLMP_MODEL): each fixture case's text
(transformers' rendering, which the native renderer reproduces) is sent as a
literal completion with echo, `max_tokens` 0 and `return_tokens_as_token_ids`,
so the echoed rows are the runtime's own IDs for that text with the GGUF's
tokenizer. They are compared with the fixture's transformers IDs and, where
apply_template.py recorded them, with llama.cpp's.
"""
import argparse
import json
import os
import pathlib
import sys
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def native_ids(base, model, text):
    body = {"model": model, "prompt": text, "max_tokens": 0, "echo": True, "logprobs": 0,
            "add_special_tokens": False, "return_tokens_as_token_ids": True}
    request = urllib.request.Request(base + "/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=120) as response:
        reply = json.loads(response.read())
    return [int(t.removeprefix("token_id:")) for t in reply["choices"][0]["logprobs"]["tokens"]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fixture", type=pathlib.Path, required=True)
    p.add_argument("--llama", type=pathlib.Path)
    p.add_argument("--out", type=pathlib.Path, required=True)
    args = p.parse_args()
    base, model = os.environ["LLMP_BASE"], os.environ["LLMP_MODEL"]
    fixture = json.loads(args.fixture.read_text())
    llama = {}
    if args.llama and args.llama.exists():
        llama = {r["name"]: r for r in json.loads(args.llama.read_text())["cases"]}
    rows, differ = [], 0
    for case in fixture["cases"]:
        if "error" in case:
            continue
        ids = native_ids(base, model, case["text"])
        row = {"name": case["name"], "native_equals_hf": ids == case["hf_ids"],
               "tokens": len(ids)}
        if not row["native_equals_hf"]:
            at = next((i for i, (a, b) in enumerate(zip(ids, case["hf_ids"])) if a != b),
                      min(len(ids), len(case["hf_ids"])))
            row.update(first_difference=at, native=ids[max(0, at - 3):at + 6],
                       hf=case["hf_ids"][max(0, at - 3):at + 6])
        if case["name"] in llama:
            row["llama_ids_equal_hf"] = llama[case["name"]].get("ids_equal")
        differ += not row["native_equals_hf"]
        rows.append(row)
        print(json.dumps(row), flush=True)
    args.out.write_text(json.dumps({"cases": rows, "differ": differ}, indent=1) + "\n")
    print(f"native IDs differ from transformers' in {differ} of {len(rows)}")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
