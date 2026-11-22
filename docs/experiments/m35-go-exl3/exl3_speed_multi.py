#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Multi-cell ExLlamaV3 generator benchmark (loads the checkpoint once)."""
import argparse
import gc
import json
import pathlib
import struct
import time

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--ids", required=True)
p.add_argument("--out", required=True)
p.add_argument("--repeats", type=int, default=3)
p.add_argument("--stride", type=int, default=1531)
p.add_argument("--cells", default="8192:64:1,1024:128:1,1024:128:2,1024:128:4")
a = p.parse_args()

import torch
from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.generator.sampler import GreedySampler
from exllamav3.version import __version__ as version

raw = pathlib.Path(a.ids).read_bytes()
ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))
config = Config.from_directory(a.model)
model = Model.from_config(config)
max_tokens = max(((int(s.split(":")[0]) + int(s.split(":")[1]) + 255) // 256 + 1) * 256 * int(s.split(":")[2])
                 for s in a.cells.split(","))
cache = Cache(model, max_num_tokens=max_tokens)
model.load(device="cuda:0")
tokenizer = Tokenizer.from_config(config)

cells_out = {}
for spec in a.cells.split(","):
    depth, gen, conc = (int(x) for x in spec.split(":"))
    generator = Generator(model, cache, tokenizer, max_batch_size=max(conc, 1))
    result = []
    for r in range(a.repeats + 1):  # first is warm-up
        for c in range(conc):
            start = ((r * conc + c) * a.stride) % (len(ids) - depth)
            prompt = torch.tensor([ids[start:start + depth]], dtype=torch.long)
            job = Job(input_ids=prompt, max_new_tokens=gen, sampler=GreedySampler(), stop_conditions=[])
            generator.enqueue(job)
        t0 = time.perf_counter()
        firsts = {}
        events = []
        while generator.num_remaining_jobs():
            for out in generator.iterate():
                if out.get("stage") == "streaming" and out.get("token_ids") is not None:
                    now = time.perf_counter()
                    key = id(out["job"])
                    firsts.setdefault(key, now)
                    events.append((now, int(out["token_ids"].numel())))
        all_first = max(firsts.values())
        after = [(t, n) for t, n in events if t > all_first]
        tokens = sum(n for _, n in events)
        if r:
            last = max(t for t, _ in events)
            result.append({
                "depth": depth,
                "gen": gen,
                "concurrency": conc,
                "prefill_s": min(firsts.values()) - t0,
                "prefill_tok_s": depth / (min(firsts.values()) - t0),
                "tokens": tokens,
                "decode_tok_s": sum(n for _, n in after) / (last - all_first),
            })
    key = f"d{depth}_g{gen}_c{conc}"
    cells_out[key] = result
    print(key, json.dumps(result), flush=True)
    del generator
    gc.collect()
    torch.cuda.empty_cache()

pathlib.Path(a.out).write_text(
    json.dumps({"engine": f"exllamav3=={version}", "torch": torch.__version__, "cells": cells_out}, indent=2) + "\n"
)
