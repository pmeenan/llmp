# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""XM6's census client (README.md), after XM3's: per mode and cell, a warm-up
round, a max_tokens=1 round and a max_tokens=GEN round of literal completions
against $LLMP_BASE, 2.5 s of quiet between rounds so kernels.py can cut the
trace by the recorded epoch times.

    client.py --out FILE [--depth 512] [--gen 48] [--cells 1,4] [--modes greedy,sampled,logprobs]
              [--reps 1]

Modes: greedy (temperature 0), sampled (temperature 0.7, top_p 0.95, top_k 40,
seeded), logprobs (greedy with logprobs 5). Every request has its own prompt
(pseudo-random IDs in [100, 20000), seeded by round and slot), so no prefix
reuse joins rounds. A round's `conc` is "<cells><mode letter>" (1g, 4s, 1l).
--reps R measures R max_tokens=GEN rounds a cell (tags gen, gen2, ...; the A/B,
ab.sh); every request's text is kept so two builds' outputs can be compared.
"""
import argparse, json, os, pathlib, random, threading, time, urllib.request

p = argparse.ArgumentParser()
p.add_argument("--out", type=pathlib.Path, required=True)
p.add_argument("--depth", type=int, default=512)
p.add_argument("--gen", type=int, default=48)
p.add_argument("--cells", default="1,4")
p.add_argument("--modes", default="greedy,sampled,logprobs")
p.add_argument("--reps", type=int, default=1)
a = p.parse_args()
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
seed = [0]  # the burst's first prompt key; request i's is seed[0] + i
MODES = {"greedy": {"temperature": 0},
         "sampled": {"temperature": 0.7, "top_p": 0.95, "top_k": 40},
         "logprobs": {"temperature": 0, "logprobs": 5}}


def prompt(n, key):
    r = random.Random(key)
    return [r.randrange(100, 20000) for _ in range(n)]


def one(n, gen, mode, out, i):
    body = {"model": os.environ["LLMP_MODEL"], "prompt": prompt(n, seed[0] + i), "max_tokens": gen,
            "ignore_eos": True, "seed": 1000 + i, **MODES[mode]}
    t0 = time.perf_counter()
    req = urllib.request.Request(os.environ["LLMP_BASE"] + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    d = json.loads(opener.open(req, timeout=900).read())
    out[i] = (time.perf_counter() - t0, d.get("usage", {}).get("completion_tokens"), d["choices"][0].get("text"))


def burst(conc, n, gen, mode, first):
    seed[0] = first
    out = [None] * conc
    th = [threading.Thread(target=one, args=(n, gen, mode, out, i)) for i in range(conc)]
    t0 = time.perf_counter(); e0 = time.time_ns()
    for t in th:
        t.start()
    for t in th:
        t.join()
    e1 = time.time_ns()
    time.sleep(2.5)
    return {"epoch_ns": [e0, e1], "conc": f"{conc}{mode[0]}", "depth": n, "gen": gen,
            "wall": max(x[0] for x in out) if all(out) else None, "per": out}


rounds = []
for mode in [m for m in a.modes.split(",") if m]:
    for c in [int(x) for x in a.cells.split(",") if x]:
        tags = ["warm", "ttft", "gen"] + [f"gen{i}" for i in range(2, a.reps + 1)]
        for j, tag in enumerate(tags):
            g = 1 if tag == "ttft" else a.gen
            # Prompts seeded by mode, cell and round: both arms send the same.
            r = burst(c, a.depth, g, mode, 1000 * (100 * list(MODES).index(mode) + c) + 10 * j)
            r["tag"] = tag; rounds.append(r)
            print(json.dumps(r), flush=True)
cells = {}
for r in rounds:
    cells.setdefault(r["conc"], {})[r["tag"]] = r
summary = []
for c, d in cells.items():
    for tag in [t for t in d if t.startswith("gen")]:
        if d[tag]["wall"] and d["ttft"]["wall"]:
            summary.append({"conc": c, "tag": tag,
                            "ms_per_step": 1e3 * (d[tag]["wall"] - d["ttft"]["wall"]) / (a.gen - 1)})
a.out.write_text(json.dumps({"rounds": rounds, "summary": summary}, indent=1))
print(json.dumps(summary))
