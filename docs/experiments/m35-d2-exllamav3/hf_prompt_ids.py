#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""D2: transformers' rendering of the reference screen's prompts, hashed as exl3_screen.py hashes them.

Run in llmp-hf-reference: apply_chat_template over the checkpoint's tokenizer for prompts 0..20
(gate.prompt(corpus, i, 2048), the screen's order), SHA-256 of the int64 IDs' bytes.
"""
import argparse
import hashlib
import json
import sys

import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--model', required=True)
p.add_argument('--corpus', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
sys.path.insert(0, '/w/docs/experiments/m35-u7e-qwen2')
from native_screen import gate  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(a.model)
corpus = gate.load_corpus(__import__('pathlib').Path(a.corpus))
rows = []
for i in range(21):
    ids = tok.apply_chat_template([{'role': 'user', 'content': gate.prompt(corpus, i, 2048)}],
                                  add_generation_prompt=True, tokenize=True)
    if hasattr(ids, 'keys'):  # transformers 5 returns a BatchEncoding
        ids = ids['input_ids']
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    rows.append({'index': i, 'tokens': len(ids),
                 'sha256': hashlib.sha256(np.asarray([ids], dtype=np.int64).tobytes()).hexdigest()})
json.dump(rows, open(a.out, 'w'), indent=1)
print(json.dumps(rows))
