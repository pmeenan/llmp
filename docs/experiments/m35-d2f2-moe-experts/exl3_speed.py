#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""ExLlamaV3's own generator: prefill and aggregate decode tok/s at CONC concurrent jobs.

    exl3_speed.py --model DIR --ids IDS.i32 --out FILE [--depth 1024] [--gen 128] [--repeats 3]
                  [--concurrency 1]

../m35-muse-glimmer-30b/exl3_speed.py with --concurrency: each repeat enqueues CONC jobs, each a
different window of the IDs (stride 1531), generating GEN greedy tokens with no stop condition.
prefill_s is job start to the first token of the last job to start streaming (CONC = 1: the
first token). Aggregate decode tok/s counts the tokens streamed after every job has its first
token, over the time from then to the last token. The first repeat is a warm-up.
"""
import argparse, json, struct, time, pathlib

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--ids", required=True)
p.add_argument("--out", required=True)
p.add_argument("--depth", type=int, default=1024)
p.add_argument("--gen", type=int, default=128)
p.add_argument("--repeats", type=int, default=3)
p.add_argument("--stride", type=int, default=1531)
p.add_argument("--concurrency", type=int, default=1)
a = p.parse_args()

import torch
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.generator.sampler import GreedySampler
from exllamav3.version import __version__ as version

raw = pathlib.Path(a.ids).read_bytes()
ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))
config = Config.from_directory(a.model)
model = Model.from_config(config)
per = ((a.depth + a.gen + 255) // 256 + 1) * 256
cache = Cache(model, max_num_tokens=per * a.concurrency)
model.load(device="cuda:0")
tokenizer = Tokenizer.from_config(config)
generator = Generator(model, cache, tokenizer, max_batch_size=max(a.concurrency, 1))
result = []
for r in range(a.repeats + 1):  # the first is a warm-up
    jobs = {}
    for c in range(a.concurrency):
        start = ((r * a.concurrency + c) * a.stride) % (len(ids) - a.depth)
        prompt = torch.tensor([ids[start:start + a.depth]], dtype=torch.long)
        job = Job(input_ids=prompt, max_new_tokens=a.gen, sampler=GreedySampler(), stop_conditions=[])
        generator.enqueue(job)
        jobs[id(job)] = job
    t0 = time.perf_counter(); firsts = {}; events = []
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
        result.append({"depth": a.depth, "concurrency": a.concurrency, "prefill_s": min(firsts.values()) - t0,
                       "prefill_tok_s": a.depth / (min(firsts.values()) - t0), "tokens": tokens,
                       "decode_tok_s": sum(n for _, n in after) / (last - all_first)})
pathlib.Path(a.out).write_text(json.dumps({"engine": f"exllamav3=={version}", "torch": torch.__version__,
                                           "result": result}, indent=1))
print(json.dumps(result))
