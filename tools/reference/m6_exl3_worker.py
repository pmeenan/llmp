#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""The M6 acceptance's persistent ExLlamaV3 process (docs/retention-policy.md
"Arms"), run inside `llmp-exl3-reference` offline by tools/m6_reference.py.

It starts without a model and keeps its interpreter and CUDA context across
loads, so no timed switch pays interpreter or context startup. Requests are
JSON lines on stdin; replies JSON lines on stdout, each flushed at once, so
the harness timestamps a token when it arrives (the client's first nonempty
token event).

  {"op": "load", "model": DIR, "cache_tokens": N, "chunk": K, "disk_cache_dir": DIR|null,
   "cpu_cache_bytes": B}
  {"op": "generate", "ids": [...], "max_new_tokens": N, "seed": S}
      -> {"ev": "tokens", "ids": [...]}* then {"ev": "done", "eos_reason", "cached_tokens", ...}
  {"op": "save"}     the restore path: upstream's disk page cache (Generator
                     disk_cache_dir, v1.7's persistent tier) flushed, written out
  {"op": "unload"}   generator closed, model unloaded, CUDA memory returned
  {"op": "exit"}

Prompts arrive as token IDs (the frozen trace's arrays); this process never
tokenizes. Greedy decoding (ArgmaxSampler) with the trace's seed.
"""

from __future__ import annotations

import gc
import json
import sys
import time

sys.dont_write_bytecode = True


def send(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def main() -> int:
    import torch
    from exllamav3 import ArgmaxSampler, Cache, Config, Generator, Job, Model, Tokenizer
    from exllamav3.version import __version__ as version

    torch.cuda.init()
    torch.zeros(1, device="cuda:0")  # the CUDA context, before any timed switch
    send({"ev": "ready", "exllamav3": version, "torch": torch.__version__})
    loaded = None  # (config, model, cache, generator)
    for line in sys.stdin:
        request = json.loads(line)
        op = request["op"]
        started = time.monotonic_ns()
        if op == "load":
            if loaded is not None:
                send({"ev": "error", "error": "a model is already loaded"})
                continue
            config = Config.from_directory(request["model"])
            model = Model.from_config(config)
            cache = Cache(model, max_num_tokens=request["cache_tokens"])
            model.load(device="cuda:0")
            disk = request.get("disk_cache_dir")
            generator = Generator(model, cache, Tokenizer.from_config(config), max_batch_size=1,
                                  max_chunk_size=request["chunk"],
                                  cpu_cache_size=request.get("cpu_cache_bytes", 0) if disk else 0,
                                  disk_cache_dir=disk,
                                  # Persist only at the harness's save, inside its timer.
                                  disk_cache_flush_on_idle=False, disk_cache_write_interval=0)
            loaded = (config, model, cache, generator)
            send({"ev": "loaded", "ns": time.monotonic_ns() - started})
        elif op == "generate":
            config, _, _, generator = loaded
            job = Job(input_ids=torch.tensor([request["ids"]], dtype=torch.long),
                      max_new_tokens=request["max_new_tokens"],
                      stop_conditions=config.eos_token_id_list,
                      sampler=ArgmaxSampler(), seed=request.get("seed"))
            generator.enqueue(job)
            done = None
            while generator.num_remaining_jobs():
                for result in generator.iterate():
                    ids = result.get("token_ids")
                    if ids is not None and ids.numel():
                        send({"ev": "tokens", "ids": ids.flatten().tolist()})
                    if result.get("stage") == "error":
                        done = {"ev": "error", "error": repr(result.get("error"))}
                    elif result.get("eos"):
                        done = {"ev": "done", "eos_reason": result.get("eos_reason"),
                                "cached_tokens": result.get("cached_tokens"),
                                "prompt_tokens": result.get("prompt_tokens"),
                                "new_tokens": result.get("new_tokens")}
            send(done or {"ev": "error", "error": "job ended without an end-of-stream result"})
        elif op == "save":
            generator = loaded[3]
            queued = generator.flush_cache_to_disk(wait=True)
            send({"ev": "saved", "pages": queued["pages"], "ns": time.monotonic_ns() - started})
        elif op == "unload":
            _, model, cache, generator = loaded
            generator.close()
            model.unload()
            del model, cache, generator
            loaded = None
            gc.collect()
            torch.cuda.empty_cache()
            send({"ev": "unloaded", "ns": time.monotonic_ns() - started})
        elif op == "exit":
            return 0
        else:
            send({"ev": "error", "error": f"unknown op {op}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
