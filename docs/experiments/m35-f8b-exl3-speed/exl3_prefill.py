# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""ExLlamaV3's prefill (and optionally decode) kernel census under torch.profiler (kineto works
inside the container on the GB10 where nsys drops records; m35-d2f1e/exl3_ops.py). Tokenizes the
corpus with the checkpoint's own tokenizer (writes /out/ids.i32 for the native arm), warms up with
one job, then profiles one job of DEPTH prompt tokens and GEN generated tokens and prints the CUDA
kernel table. Unprofiled prefill and decode rates of a second warm job are printed first.

    exl3_prefill.py --model /ckpt --corpus /corpus.txt --out /out/prof-2-7680 --depth 7680 --gen 1
"""
import argparse, json, pathlib, struct, time

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--corpus", required=True)
p.add_argument("--out", required=True)
p.add_argument("--depth", type=int, default=7680)
p.add_argument("--gen", type=int, default=1)
p.add_argument("--chunk", type=int, default=2048)
p.add_argument("--concurrency", type=int, default=1)
p.add_argument("--tokenize-only", action="store_true")
a = p.parse_args()

import torch
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.generator.sampler import GreedySampler
from exllamav3.version import __version__ as version
from torch.profiler import profile, ProfilerActivity

out = pathlib.Path(a.out)
out.mkdir(parents=True, exist_ok=True)
config = Config.from_directory(a.model)
tokenizer = Tokenizer.from_config(config)
text = pathlib.Path(a.corpus).read_text(encoding="utf-8", errors="replace")
ids = tokenizer.encode(text[: 4_000_000], add_bos=False)[0].tolist()
(out / "ids.i32").write_bytes(struct.pack(f"<{len(ids)}i", *ids))
print(f"{len(ids)} ids", flush=True)
if a.tokenize_only:
    raise SystemExit(0)
model = Model.from_config(config)
per = ((a.depth + a.gen + 255) // 256 + 1) * 256
cache = Cache(model, max_num_tokens=per * a.concurrency)
model.load(device="cuda:0")
generator = Generator(model, cache, tokenizer, max_batch_size=max(a.concurrency, 1),
                      max_chunk_size=a.chunk)


def run(seed, gen):
    t0 = time.perf_counter(); firsts = {}; last = t0; n = 0
    for c in range(a.concurrency):
        start = ((seed * a.concurrency + c) * 1531) % (len(ids) - a.depth)
        job = Job(input_ids=torch.tensor([ids[start:start + a.depth]], dtype=torch.long),
                  max_new_tokens=gen, sampler=GreedySampler(), stop_conditions=[])
        generator.enqueue(job)
    while generator.num_remaining_jobs():
        for o in generator.iterate():
            if o.get("stage") == "streaming" and o.get("token_ids") is not None:
                now = time.perf_counter(); firsts.setdefault(id(o["job"]), now); last = now
                n += int(o["token_ids"].numel())
    torch.cuda.synchronize()
    first = min(firsts.values())
    return {"prefill_tok_s": a.depth * a.concurrency / (max(firsts.values()) - t0),
            "decode_tok_s": (n - len(firsts)) / (last - max(firsts.values())) if gen > 1 else None}

run(0, max(a.gen, 2))
r = run(1, max(a.gen, 2))
print("unprofiled", json.dumps(r), flush=True)
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    run(2, a.gen)
table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=60, max_name_column_width=140)
print(table)
rows = [{"name": e.key, "count": e.count, "cuda_us": e.device_time_total if hasattr(e, "device_time_total") else e.cuda_time_total}
        for e in prof.key_averages()]
(out / "kernels.json").write_text(json.dumps({"engine": f"exllamav3=={version}", "torch": torch.__version__,
                                              "depth": a.depth, "gen": a.gen, "chunk": a.chunk,
                                              "unprofiled": r, "kernels": rows}, indent=1))
