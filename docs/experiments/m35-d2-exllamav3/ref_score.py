#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""D2: ExLlamaV3's per-target log-likelihood of the token IDs a native score recorded.

Reads the native literal-completion score (`tokens` as `token_id:N`), runs one
Model.forward over all of them (flash_attn_nc, as tools/reference/logits_exl3.py and upstream's
eval/ppl.py), and writes each target's float64 log-softmax with the IDs' SHA-256.
"""
import argparse
import hashlib
import json

p = argparse.ArgumentParser()
p.add_argument('--model', required=True)
p.add_argument('--score', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()

import torch  # noqa: E402
from exllamav3 import Config, Model  # noqa: E402
from exllamav3.version import __version__ as version  # noqa: E402

score = json.load(open(a.score))
ids = [int(t.split(':', 1)[1]) for t in score['choices'][0]['logprobs']['tokens']]
torch.manual_seed(0)
config = Config.from_directory(a.model)
model = Model.from_config(config)
model.load(device='cuda:0')
with torch.inference_mode():
    x = torch.tensor([ids], dtype=torch.long)
    out = model.forward(x, {'attn_mode': 'flash_attn_nc'})[0]
    lp = torch.log_softmax(out[:-1].double(), dim=-1)
    target = lp.gather(1, x[0, 1:].to(lp.device)[:, None])[:, 0].tolist()
json.dump({'exllamav3': version, 'torch': torch.__version__, 'ids': len(ids),
           'ids_sha256': hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
           'target_logprobs': target}, open(a.out, 'w'))
print(a.out, len(ids), -sum(target) / len(target))
