#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""ExLlamaV3's own generator on one prompt: prefill and decode tok/s (README.md section 9).

    exl3_speed.py --model DIR --ids IDS.i32 --out FILE [--depth 8192] [--gen 128] [--repeats 3]

Run in the llmp-exl3-reference image (gate2.sh exl3-speed). Each repeat takes a different
window of the IDs (bench.py's stride), generates GEN greedy tokens with no stop condition and
reports: prefill_s (job start to the first token), decode tok/s = (GEN - 1) / (first token to
last token). F16 K/V cache is ExLlamaV3's default layer; the cache holds depth + GEN tokens.
"""
import argparse, json, struct, sys, time, pathlib

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--ids", required=True)
p.add_argument("--out", required=True)
p.add_argument("--depth", type=int, default=8192)
p.add_argument("--gen", type=int, default=128)
p.add_argument("--repeats", type=int, default=3)
p.add_argument("--stride", type=int, default=1531)
a = p.parse_args()

import torch
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.generator.sampler import GreedySampler
from exllamav3.version import __version__ as version

raw = pathlib.Path(a.ids).read_bytes()
ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))
config = Config.from_directory(a.model)
model = Model.from_config(config)
cache = Cache(model, max_num_tokens=((a.depth + a.gen + 255) // 256 + 1) * 256)
model.load(device="cuda:0")
tokenizer = Tokenizer.from_config(config)
generator = Generator(model, cache, tokenizer)
result = []
for r in range(a.repeats + 1):  # the first is a warm-up
    start = (r * a.stride) % (len(ids) - a.depth)
    prompt = torch.tensor([ids[start:start + a.depth]], dtype=torch.long)
    job = Job(input_ids=prompt, max_new_tokens=a.gen, sampler=GreedySampler(), stop_conditions=[])
    generator.enqueue(job)
    t0 = time.perf_counter(); first = last = None; tokens = 0
    while generator.num_remaining_jobs():
        for out in generator.iterate():
            if out.get("stage") == "streaming" and out.get("token_ids") is not None:
                now = time.perf_counter()
                n = int(out["token_ids"].numel())
                if first is None:
                    first = now
                tokens += n; last = now
    if r:
        result.append({"depth": a.depth, "prefill_s": first - t0, "prefill_tok_s": a.depth / (first - t0),
                       "tokens": tokens, "decode_tok_s": (tokens - 1) / (last - first)})
pathlib.Path(a.out).write_text(json.dumps({"engine": f"exllamav3=={version}", "torch": torch.__version__,
                                           "result": result}, indent=1))
print(json.dumps(result))
