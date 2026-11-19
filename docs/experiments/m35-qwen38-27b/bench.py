#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Speed and concurrency client for the Qwen3.8-27B Q-gate (README.md).

The same exact-ID requests go to either engine, non-streamed (llmpalooza's
literal completions refuse `stream`), greedy, no prompt cache:

    bench.py speed --api llmp|llama --base URL --ids IDS.i32 --out FILE
                   [--depths 8192,32768] [--gen 128] [--repeats 3]
        Per depth and repeat (each repeat a different window of the IDs):
        a 1-token request (its wall time is the prefill) and a GEN-token
        request; decode tok/s = (tokens - 1) / (wall_gen - wall_1). With --gen-long N
        (F5) a third request of N tokens: decode_slope_tok_s =
        (tokens_N - tokens) / (wall_N - wall_gen). Use the slope for decode
        A/Bs (G4b, 2026-11-13): decode_tok_s divides GEN - 1 tokens by the
        difference of two walls that each prefill DEPTH tokens, and at 32K and
        128 tokens prefill variance (0.1-0.4 s) is a large part of the 1.6 s it
        divides by (docs/experiments/m35-g4-fa-accumulation/README.md, section 6).
    bench.py batch --api llmp|llama --base URL --ids IDS.i32 --out FILE
                   [--cells 1,2,4,8,12] [--prompt 1024] [--gen 128]
        For each cell C, C distinct prompts released together, each with
        GEN tokens and again with 1 (the prefill wall); aggregate decode
        tok/s = sum(tokens - 1) / (wall_gen - wall_1). Every prompt also
        runs alone with its top-2 log probabilities: each request's tokens
        must equal its solo tokens, or part first at a solo near-tie
        (top-1 minus top-2 below prereg.json's near_tie_margin_nats).
    bench.py long --api llmp|llama --base URL --ids IDS.i32 --out FILE [--length N] [--gen 16]
        One prompt of N IDs (the IDs repeated to length), GEN tokens.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import struct
import sys
import threading
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
STRIDE = 1531


class Memory(threading.Thread):
    """MemAvailable every 100 ms; the peak is the largest drop from LLMP_MEM_BEFORE_KB, the
    whole node's MemAvailable job.sh read before it started the engine."""

    def __init__(self):
        super().__init__(daemon=True)
        self.least = None
        self.running = True

    @staticmethod
    def sample():
        with open("/proc/meminfo") as meminfo:
            return {line.split(":")[0]: int(line.split()[1]) for line in meminfo
                    if line.split(":")[0] in ("MemAvailable", "MemFree", "Cached", "Shmem")}

    @staticmethod
    def engine_rss_kb():
        """The serving process's VmRSS (llmp-runtime or llama-server), 0 if none is found."""
        total = 0
        for proc in pathlib.Path("/proc").iterdir():
            if not proc.name.isdigit():
                continue
            try:
                if (proc / "comm").read_text().strip() not in ("llmp-runtime", "llama-server"):
                    continue
                for line in (proc / "status").read_text().splitlines():
                    if line.startswith("VmRSS:"):
                        total += int(line.split()[1])
            except OSError:
                continue
        return total

    def run(self):
        self.peak_rss_kb = 0
        self.first = self.sample()  # when the client starts: the engine is ready
        self.at_least = self.first
        while self.running:
            now = self.sample()
            now["EngineRSS"] = self.engine_rss_kb()
            self.peak_rss_kb = max(self.peak_rss_kb, now["EngineRSS"])
            if self.least is None or now["MemAvailable"] < self.least:
                self.least, self.at_least = now["MemAvailable"], now
            time.sleep(0.1)

    def detail(self):
        return {"before_kb": int(os.environ.get("LLMP_MEM_BEFORE_KB", "0")),
                "ready": getattr(self, "first", None), "at_peak": getattr(self, "at_least", None),
                "peak_engine_rss_kb": getattr(self, "peak_rss_kb", None)}

    def peak_gib(self):
        before = os.environ.get("LLMP_MEM_BEFORE_KB")
        if before is None or self.least is None:
            return None
        return (int(before) - self.least) / (1 << 20)


def read_ids(path: pathlib.Path) -> list[int]:
    raw = path.read_bytes()
    return list(struct.unpack(f"<{len(raw) // 4}i", raw))


def post(base: str, path: str, body: dict) -> dict:
    request = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=3600) as response:
        return json.loads(response.read())


IGNORE_EOS = False  # --ignore-eos: every request generates its GEN tokens (llmp only)


def complete(api: str, base: str, model: str, prompt: list[int], gen: int,
             probs: bool = False) -> dict:
    """One greedy completion: its wall time, generated IDs and (with probs) top-2 margins."""
    started = time.monotonic()
    if api == "llmp":
        body = {"model": model, "prompt": prompt, "max_tokens": gen, "temperature": 0,
                "return_tokens_as_token_ids": True}
        if IGNORE_EOS:
            body["ignore_eos"] = True
        if probs:
            body["logprobs"] = 2
        reply = post(base, "/v1/completions", body)
        wall = time.monotonic() - started
        choice = reply["choices"][0]
        tokens, margins, first = None, None, None
        if probs:
            lp = choice["logprobs"]
            tokens = [int(t.removeprefix("token_id:")) for t in lp["tokens"]]
            margins = []
            for top in lp["top_logprobs"]:
                values = sorted(top.values(), reverse=True)
                margins.append(values[0] - values[1] if len(values) > 1 else float("inf"))
            if lp["top_logprobs"]:
                first = {str(int(k.removeprefix("token_id:"))): v
                         for k, v in lp["top_logprobs"][0].items()}
        count = reply["usage"]["completion_tokens"]
        return {"wall": wall, "count": count, "tokens": tokens, "margins": margins,
                "first": first, "finish": choice.get("finish_reason")}
    body = {"prompt": prompt, "n_predict": gen, "temperature": 0, "top_k": 1,
            "cache_prompt": False, "return_tokens": True}
    if probs:
        body["n_probs"] = 2
    reply = post(base, "/completion", body)
    wall = time.monotonic() - started
    tokens, margins, first = reply.get("tokens"), None, None
    if probs:
        margins = []
        for step in reply["completion_probabilities"]:
            values = sorted((t["logprob"] for t in step["top_logprobs"]), reverse=True)
            margins.append(values[0] - values[1] if len(values) > 1 else float("inf"))
        if reply["completion_probabilities"]:
            first = {str(t["id"]): t["logprob"]
                     for t in reply["completion_probabilities"][0]["top_logprobs"]}
    return {"wall": wall, "count": reply["tokens_predicted"], "tokens": tokens,
            "margins": margins, "first": first, "timings": reply.get("timings"),
            "finish": reply.get("stop_type")}


def together(api, base, model, prompts, gen, probs=False):
    results = [None] * len(prompts)
    barrier = threading.Barrier(len(prompts))

    def one(i):
        barrier.wait()
        results[i] = complete(api, base, model, prompts[i], gen, probs)

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(prompts))]
    started = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return time.monotonic() - started, results


def speed(args, ids):
    rows = []
    for depth in args.depths:
        if args.warmup:
            # F5: a throwaway 1-token request at this depth (the last window of the IDs), so the
            # first measured repeat does not pay the engine's plans or caches.
            complete(args.api, args.base, args.model, ids[-depth:], 1)
        for r in range(args.repeats):
            prompt = ids[r * STRIDE:r * STRIDE + depth]
            if len(prompt) != depth:
                raise SystemExit("not enough IDs for this depth")
            one = complete(args.api, args.base, args.model, prompt, 1)
            full = complete(args.api, args.base, args.model, prompt, args.gen)
            decode = (full["count"] - 1) / (full["wall"] - one["wall"])
            row = {"depth": depth, "repeat": r, "prefill_s": one["wall"],
                   "prefill_tok_s": depth / one["wall"], "gen_wall_s": full["wall"],
                   "tokens": full["count"], "decode_tok_s": decode,
                   "timings": full.get("timings")}
            if args.gen_long:
                # F5: a second, longer generation of the same prompt; the decode rate is the
                # slope between the two (GEN and GEN_LONG tokens), so one run's prefill
                # variance (0.1 to 0.4 s at 32K, 10% of 128 tokens' decode) stays a small
                # part of the span it divides by. The same method for both engines.
                longer = complete(args.api, args.base, args.model, prompt, args.gen_long)
                row["decode_slope_tok_s"] = ((longer["count"] - full["count"]) /
                                             (longer["wall"] - full["wall"]))
                row["gen_long_wall_s"] = longer["wall"]
                row["tokens_long"] = longer["count"]
            print(json.dumps(row), flush=True)
            rows.append(row)
    return rows


def batch(args, ids):
    near = json.loads((HERE / "prereg.json").read_text())["bounds"]["near_tie_margin_nats"]
    most = max(args.cells)
    prompts = [ids[i * STRIDE:i * STRIDE + args.prompt] for i in range(most)]
    # --no-solo (F17): an engine without completion log probabilities (TensorFold's
    # ID-prompt route) is timed only; its greedy cross-check is not made.
    solo = [] if args.no_solo else [complete(args.api, args.base, args.model, p, args.gen, probs=True)
                                    for p in prompts]
    cells = []
    for cell in args.cells:
        wall1, _ = together(args.api, args.base, args.model, prompts[:cell], 1)
        wall, results = together(args.api, args.base, args.model, prompts[:cell], args.gen,
                                 probs=not args.no_solo)
        tokens = sum(r["count"] - 1 for r in results)
        greedy = []
        for i, r in enumerate(results if solo else []):
            mine, ref = r["tokens"], solo[i]["tokens"]
            part = next((k for k in range(min(len(mine), len(ref))) if mine[k] != ref[k]), None)
            if part is None and len(mine) != len(ref):
                part = min(len(mine), len(ref))
            margin = solo[i]["margins"][part] if part is not None and part < len(ref) else None
            # The prompt's own last row (prefill alone or joined): the log
            # probability of each first-step top-2 token both runs list.
            shared = set(r["first"] or {}) & set(solo[i]["first"] or {})
            first_delta = max((abs(r["first"][t] - solo[i]["first"][t]) for t in shared),
                              default=None)
            greedy.append({"request": i, "equal": part is None, "parts_at": part,
                           "solo_margin": margin, "first_delta": first_delta,
                           "first_shared": len(shared),
                           "near_tie": part is not None and margin is not None and margin < near})
        row = {"cell": cell, "prefill_wall_s": wall1, "wall_s": wall, "tokens": tokens,
               "decode_tok_s": tokens / (wall - wall1),
               "greedy_ok": all(g["equal"] or g["near_tie"] for g in greedy) if solo else None,
               "greedy": greedy}
        print(json.dumps({k: v for k, v in row.items() if k != "greedy"}), flush=True)
        cells.append(row)
    # solo_tokens (D2f-2c): each request's solo greedy tokens, for comparing arms.
    return {"solo_counts": [s["count"] for s in solo], "solo_tokens": [s["tokens"] for s in solo],
            "cells": cells}


def long(args, ids):
    """One prompt of LENGTH IDs (the corpus IDs repeated) and GEN tokens: the longest context."""
    prompt = (ids * (args.length // len(ids) + 1))[:args.length]
    one = complete(args.api, args.base, args.model, prompt, args.gen, probs=True)
    row = {"length": args.length, "wall_s": one["wall"], "tokens": one["count"],
           "generated": one["tokens"], "finish": one["finish"], "timings": one.get("timings")}
    print(json.dumps(row), flush=True)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["speed", "batch", "long"])
    parser.add_argument("--api", choices=["llmp", "llama"], required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--model", default="qwen27")
    parser.add_argument("--ids", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--depths", type=lambda s: [int(x) for x in s.split(",")],
                        default=[8192, 32768])
    parser.add_argument("--cells", type=lambda s: [int(x) for x in s.split(",")],
                        default=[1, 2, 4, 8, 12])
    parser.add_argument("--prompt", type=int, default=1024)
    parser.add_argument("--gen", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", action="store_true",
                        help="speed: a throwaway 1-token request at each depth first")
    parser.add_argument("--gen-long", type=int, default=0,
                        help="speed: also a GEN_LONG-token request; decode_slope_tok_s is the "
                             "rate between it and the GEN-token one")
    parser.add_argument("--length", type=int, default=262144 - 64)
    parser.add_argument("--no-solo", action="store_true",
                        help="batch: time the cells only, no solo log-probability cross-check")
    parser.add_argument("--ignore-eos", action="store_true",
                        help="llmp: generate GEN tokens past the model's stop tokens (F11-2b)")
    args = parser.parse_args()
    global IGNORE_EOS
    IGNORE_EOS = args.ignore_eos
    ids = read_ids(args.ids)
    memory = Memory()
    memory.start()
    result = {"speed": speed, "batch": batch, "long": long}[args.mode](args, ids)
    memory.running = False
    peak = memory.peak_gib()
    print(f"peak MemAvailable drop {peak} GiB", flush=True)
    args.out.write_text(json.dumps({"mode": args.mode, "api": args.api, "peak_gib": peak,
                                    "memory": memory.detail(),
                                    "result": result}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
