#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""prompts-short-turn.json by prereg.json's "quality_turn_format" rule.

Gemma 4's instruct checkpoints are not raw-text language models (RE-056): each
text is scored as the model's own turn, `<bos>`, then tools/k1_quality.py's
GEMMA4_TURN (encoded by the checkpoint's own tokenizer, no special tokens
added), then the text's IDs unchanged. The wrapper ends with a special token,
so the text's tokenization does not depend on it. Each document records
`text_from`, the first position whose row scores a text token; only those
rows count (turn_rows.py). Five texts: F16's document (the first 1,023 IDs
of prompts-short.json, as the <bos> phase) and the four -docs documents'
1,023 IDs after their <bos>. Runs in the transformers image.
"""
import argparse
import json
import pathlib

GEMMA4_TURN = (  # tools/k1_quality.py
    "<|turn>user\nWrite the next part of the project documentation.<turn|>\n"
    "<|turn>model\n<|channel>thought\n<channel|>"
)
BOS = 2

p = argparse.ArgumentParser()
p.add_argument("--tokenizer", required=True, help="the BF16 checkpoint's directory")
p.add_argument("--short", help="prompts-short.json (omitted: only the --docs documents, the fresh-rows gate)")
p.add_argument("--docs", required=True, help="prompts-short-docs.json")
p.add_argument("--out", required=True)
a = p.parse_args()
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(a.tokenizer)
wrap = tok(GEMMA4_TURN, add_special_tokens=False)["input_ids"]
for special in ("<|turn>", "<turn|>", "<|channel>", "<channel|>"):
    sid = tok.convert_tokens_to_ids(special)
    assert isinstance(sid, int) and sid != tok.unk_token_id and sid in wrap, (special, sid)
assert wrap[-1] == tok.convert_tokens_to_ids("<channel|>"), wrap
assert tok.decode(wrap) == GEMMA4_TURN, tok.decode(wrap)
assert tok.bos_token_id == BOS, tok.bos_token_id
docs = json.loads(pathlib.Path(a.docs).read_text())["documents"]
texts = []
if a.short:
    short = json.loads(pathlib.Path(a.short).read_text())["documents"]
    assert len(short[0]["ids"]) >= 1023 and short[0]["ids"][0] != BOS
    texts.append(("f16-short", short[0]["ids"][:1023]))
for d in docs:
    assert d["ids"][0] == BOS and len(d["ids"]) == 1024, d["id"]
    texts.append((d["id"], d["ids"][1:]))
head = [BOS] + wrap
out = {"format": "llmp-logit-prompts/1",
       "source": f"D2f-2 quality_turn_format: <bos>, GEMMA4_TURN ({len(wrap)} IDs {wrap}), then the text's "
                 "1,023 IDs (F16's document; the four -docs documents); only rows at text_from and "
                 "after are scored",
       "documents": [{"id": n, "ids": head + t, "text_from": len(head)} for n, t in texts]}
pathlib.Path(a.out).write_text(json.dumps(out) + "\n")
print(len(wrap), wrap, [len(d["ids"]) for d in out["documents"]])
