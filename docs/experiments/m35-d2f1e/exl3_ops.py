# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""ExLlamaV3's per-module decode census without CUPTI (nsys drops its graph-node kernel records
on the GB10, prereg.json "discovery"): every block module's forward (attn_norm, attn, attn_post_norm,
mlp_norm, mlp, mlp_post_norm) and the model's head modules are bracketed by CUDA events on the
current stream during a generator run like exl3_speed.py's; the last --steps decode steps are
summed per module name and class. With graphs on, each attention and MLP module is one graph
launch, so the bracket is its device time (the CPU runs far ahead). Optionally (--profile) a
torch.profiler pass over the last steps prints the kernel table if CUPTI works.

    exl3_ops.py --model /ckpt --ids /ids/ids.i32 --out /out/ops-c4.json --depth 1024 --gen 40 --concurrency 4
"""
import argparse, json, pathlib, struct, time

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--ids", required=True)
p.add_argument("--out", required=True)
p.add_argument("--depth", type=int, default=1024)
p.add_argument("--gen", type=int, default=40)
p.add_argument("--steps", type=int, default=24)
p.add_argument("--stride", type=int, default=1531)
p.add_argument("--concurrency", type=int, default=1)
p.add_argument("--profile", action="store_true")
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

records = []  # (step, name, cls, start_event, end_event)
state = {"step": 0, "rows": 0}


def wrap(inst, name):
    orig = inst.forward
    cls = type(inst).__name__

    def fwd(x, params, *args, **kw):
        if name == "step-marker":
            state["step"] += 1
            state["rows"] = int(x.shape[0] * x.shape[1]) if x.dim() >= 2 else int(x.numel())
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        y = orig(x, params, *args, **kw)
        e.record()
        records.append((state["step"], name, cls, s, e))
        return y

    inst.forward = fwd


top = list(getattr(model, "modules", []))
blocks = 0
for i, m in enumerate(top):
    cls = type(m).__name__
    if cls == "TransformerBlock":
        for attr in ("attn_norm", "attn", "attn_post_norm", "mlp_norm", "mlp", "mlp_post_norm"):
            sub = getattr(m, attr, None)
            if sub is not None:
                kind = type(getattr(m, "attn", None)).__name__ if attr in ("attn",) else ""
                wrap(sub, f"{attr}{'/' + kind if kind else ''}")
        blocks += 1
    else:
        wrap(m, "step-marker" if i == 0 else f"top/{cls}/{getattr(m, 'key', i)}")
print(f"wrapped {blocks} blocks and {len(top) - blocks} top-level modules", flush=True)

jobs = {}
for c in range(a.concurrency):
    start = (c * a.stride) % (len(ids) - a.depth)
    prompt = torch.tensor([ids[start:start + a.depth]], dtype=torch.long)
    job = Job(input_ids=prompt, max_new_tokens=a.gen, sampler=GreedySampler(), stop_conditions=[])
    generator.enqueue(job)
    jobs[id(job)] = job
steps_wall = []
prof = None
while generator.num_remaining_jobs():
    t0 = time.perf_counter()
    generator.iterate()
    steps_wall.append(time.perf_counter() - t0)
torch.cuda.synchronize()

last_step = state["step"]
first = last_step - a.steps + 1
agg = {}
for step, name, cls, s, e in records:
    if step < first:
        continue
    ms = s.elapsed_time(e)
    d = agg.setdefault(name, {"cls": cls, "ms": 0.0, "n": 0})
    d["ms"] += ms
    d["n"] += 1
per_step = {k: {"cls": v["cls"], "ms_per_step": v["ms"] / a.steps, "launches_per_step": v["n"] / a.steps} for k, v in agg.items()}
wall = steps_wall[-a.steps:]
summary = {"engine": f"exllamav3=={version}", "torch": torch.__version__, "depth": a.depth, "concurrency": a.concurrency,
           "steps": a.steps, "rows_last_step": state["rows"], "step_wall_ms": {"mean": 1e3 * sum(wall) / len(wall), "min": 1e3 * min(wall), "max": 1e3 * max(wall)},
           "modules": per_step, "sum_ms_per_step": sum(v["ms_per_step"] for v in per_step.values())}
pathlib.Path(a.out).write_text(json.dumps(summary, indent=1))
print(json.dumps({k: (round(v["ms_per_step"], 3), v["launches_per_step"]) for k, v in sorted(per_step.items(), key=lambda kv: -kv[1]["ms_per_step"])}, indent=1))
print("step wall ms", summary["step_wall_ms"], "sum of modules", round(summary["sum_ms_per_step"], 3))

if a.profile:
    from torch.profiler import profile, ProfilerActivity
    jobs = {}
    for c in range(a.concurrency):
        start = ((a.concurrency + c) * a.stride) % (len(ids) - a.depth)
        prompt = torch.tensor([ids[start:start + a.depth]], dtype=torch.long)
        job = Job(input_ids=prompt, max_new_tokens=a.gen, sampler=GreedySampler(), stop_conditions=[])
        generator.enqueue(job)
    n = 0
    while generator.num_remaining_jobs():
        n += 1
        if n == a.gen - 8:
            prof = profile(activities=[ProfilerActivity.CUDA], record_shapes=False)
            prof.__enter__()
        generator.iterate()
    torch.cuda.synchronize()
    prof.__exit__(None, None, None)
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=60))
    prof.export_chrome_trace(str(pathlib.Path(a.out).with_suffix(".trace.json")))
