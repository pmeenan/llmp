#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""D2: the reference screen's per-prompt input_sha256 against transformers' rendering.

    prompt_identity.py HF_PROMPT_IDS.json REF_RESULT.json [REF_RESULT.json ...]

exl3_screen.py takes prompts in order: per pass, C1 then C2 then C4 (1, 2 and 4 prompts),
three passes, so prompt i of the corpus is the i-th hash in that order.
"""
import json
import sys

hf = {r['index']: r['sha256'] for r in json.load(open(sys.argv[1]))}
ok = True
for path in sys.argv[2:]:
    r = json.load(open(path))
    hashes = [h for p in r['passes'] for c in ('C1', 'C2', 'C4') for h in p['cells'][c]['input_sha256']]
    same = [hf[i] == h for i, h in enumerate(hashes)]
    print(path, f'{sum(same)}/{len(same)} prompts identical to transformers')
    ok &= all(same)
print('pass' if ok else 'FAIL')
