#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""X-turn-text.jsonl from X-turn.jsonl: the dump's header and only the rows
that score a text token (position >= the document's text_from in
prompts-short-turn.json; prereg.json "quality_turn_format"). Every engine's
dump is cut the same way before any bound or comparison. Refuses a dump of
another prompts file and a document without all of its text rows.
"""
import argparse
import hashlib
import json
import pathlib

p = argparse.ArgumentParser()
p.add_argument("--prompts", required=True, help="prompts-short-turn.json")
p.add_argument("dumps", nargs="+", help="X-turn.jsonl files")
a = p.parse_args()
raw = pathlib.Path(a.prompts).read_bytes()
sha = hashlib.sha256(raw).hexdigest()
docs = json.loads(raw)["documents"]
for src in map(pathlib.Path, a.dumps):
    assert src.name.endswith("-turn.jsonl"), src
    lines = src.read_text().splitlines()
    header = json.loads(lines[0])
    assert header.get("prompts_sha256") == sha, (src, header.get("prompts_sha256"))
    kept, seen = [lines[0]], set()
    for line in lines[1:]:
        row = json.loads(line)
        d, pos = row["document"], row["position"]
        if pos >= docs[d]["text_from"]:
            kept.append(line)
            seen.add((d, pos))
    want = {(d, q) for d, doc in enumerate(docs) for q in range(doc["text_from"], len(doc["ids"]))}
    assert seen == want, (src, len(seen), len(want))
    dst = src.with_name(src.name[: -len(".jsonl")] + "-text.jsonl")
    dst.write_text("\n".join(kept) + "\n")
    print(dst.name, len(kept) - 1, hashlib.sha256(dst.read_bytes()).hexdigest())
