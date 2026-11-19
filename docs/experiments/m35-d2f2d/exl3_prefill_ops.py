# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""ExLlamaV3's prefill census: one cold DEPTH-token job, 1 generated token, per module CUDA-event
brackets (D2f-1e's exl3_ops.py wrapping) summed over the prefill's steps, then a torch.profiler
pass over a second cold job for the kernel table (CUPTI).

    exl3_prefill_ops.py --model /ckpt --ids /ids.i32 --out ops.json --depth 2048 [--chunk 2048]
"""
import argparse, json, pathlib, struct, time

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--ids", required=True)
p.add_argument("--out", required=True)
p.add_argument("--depth", type=int, default=2048)
p.add_argument("--chunk", type=int, default=2048)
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
per = ((a.depth + 8 + 255) // 256 + 1) * 256
cache = Cache(model, max_num_tokens=per)
model.load(device="cuda:0")
tokenizer = Tokenizer.from_config(config)
generator = Generator(model, cache, tokenizer, max_batch_size=1, max_chunk_size=a.chunk)
records = []
state = {"on": False}


def wrap(inst, name):
    orig = inst.forward
    cls = type(inst).__name__

    def fwd(x, params, *args, **kw):
        if not state["on"]:
            return orig(x, params, *args, **kw)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        y = orig(x, params, *args, **kw)
        e.record()
        records.append((name, cls, s, e))
        return y

    inst.forward = fwd


for i, m in enumerate(list(getattr(model, "modules", []))):
    cls = type(m).__name__
    if cls == "TransformerBlock":
        for attr in ("attn_norm", "attn", "attn_post_norm", "mlp_norm", "mlp", "mlp_post_norm"):
            sub = getattr(m, attr, None)
            if sub is not None:
                wrap(sub, attr)
    else:
        wrap(m, f"top/{cls}/{getattr(m, 'key', i)}")


def run(window):
    start = (window * a.stride) % (len(ids) - a.depth)
    job = Job(input_ids=torch.tensor([ids[start:start + a.depth]], dtype=torch.long), max_new_tokens=1,
              sampler=GreedySampler(), stop_conditions=[])
    generator.enqueue(job)
    t0 = time.perf_counter()
    while generator.num_remaining_jobs():
        generator.iterate()
    torch.cuda.synchronize()
    return time.perf_counter() - t0


run(0)  # warm-up
state["on"] = True
wall = run(1)
state["on"] = False
agg = {}
for name, cls, s, e in records:
    d = agg.setdefault(name, {"cls": cls, "ms": 0.0, "n": 0})
    d["ms"] += s.elapsed_time(e)
    d["n"] += 1
tot = sum(v["ms"] for v in agg.values())
out = {"engine": f"exllamav3=={version}", "depth": a.depth, "chunk": a.chunk, "prefill_wall_ms": 1e3 * wall,
       "tok_s": a.depth / wall, "sum_module_ms": tot,
       "modules": {k: {"cls": v["cls"], "ms": v["ms"], "launches": v["n"]} for k, v in agg.items()}}
pathlib.Path(a.out).write_text(json.dumps(out, indent=1))
print(json.dumps({k: (round(v["ms"], 2), v["n"]) for k, v in sorted(agg.items(), key=lambda kv: -kv[1]["ms"])}, indent=1))
print("prefill wall ms", round(1e3 * wall, 1), "tok/s", round(a.depth / wall, 1), "sum of modules ms", round(tot, 1))
from torch.profiler import profile, ProfilerActivity
prof = profile(activities=[ProfilerActivity.CUDA], record_shapes=False)
prof.__enter__()
run(2)
prof.__exit__(None, None, None)
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=40))
