# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""XM3's census client (README.md): bursts of greedy literal completions against
$LLMP_BASE, each burst a warm-up round then a measured round, 2.5 s of quiet
between rounds so census.py can cut the trace into rounds by
the epoch times recorded per round.

    client.py --out FILE [--depth 512] [--gen 48] [--cells 1,2,4] [--prefill 4096]

Every request has its own prompt (pseudo-random IDs in [100, 20000), seeded by
round and slot, valid in every served vocabulary), so no prefix reuse joins
rounds. Per measured decode round: wall of a max_tokens=1 round (TTFT) and of a
max_tokens=GEN round; ms/token = (T_gen - T_1) / (GEN - 1) per request.
"""
import argparse, json, os, pathlib, random, threading, time, urllib.request

p = argparse.ArgumentParser()
p.add_argument("--out", type=pathlib.Path, required=True)
p.add_argument("--depth", type=int, default=512)
p.add_argument("--gen", type=int, default=48)
p.add_argument("--cells", default="1,2,4")
p.add_argument("--prefill", type=int, default=4096)
a = p.parse_args()
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
seed = [0]


def prompt(n):
    seed[0] += 1
    r = random.Random(seed[0])
    return [r.randrange(100, 20000) for _ in range(n)]


def one(n, gen, out, i):
    body = {"model": os.environ["LLMP_MODEL"], "prompt": prompt(n), "max_tokens": gen,
            "temperature": 0, "ignore_eos": True}
    t0 = time.perf_counter()
    req = urllib.request.Request(os.environ["LLMP_BASE"] + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    d = json.loads(opener.open(req, timeout=900).read())
    out[i] = (time.perf_counter() - t0, d.get("usage", {}).get("completion_tokens"))


def burst(conc, n, gen):
    out = [None] * conc
    th = [threading.Thread(target=one, args=(n, gen, out, i)) for i in range(conc)]
    t0 = time.perf_counter(); e0 = time.time_ns()
    for t in th:
        t.start()
    for t in th:
        t.join()
    e1 = time.time_ns()
    time.sleep(2.5)
    return {"epoch_ns": [e0, e1], "conc": conc, "depth": n, "gen": gen, "wall": max(x[0] for x in out) if all(out) else None,
            "per": out}


rounds = []
for c in [int(x) for x in a.cells.split(",") if x]:
    for tag in ("warm", "ttft", "gen"):
        g = 1 if tag == "ttft" else a.gen
        r = burst(c, a.depth, g); r["tag"] = tag; rounds.append(r)
        print(json.dumps(r), flush=True)
if a.prefill:
    for tag in ("pwarm", "prefill"):
        r = burst(1, a.prefill, 1); r["tag"] = tag; rounds.append(r)
        print(json.dumps(r), flush=True)
cells = {}
for r in rounds:
    cells.setdefault(r["conc"], {})[r["tag"]] = r
summary = []
for c, d in cells.items():
    if "gen" in d and "ttft" in d and d["gen"]["wall"] and d["ttft"]["wall"]:
        summary.append({"conc": c, "ms_per_step": 1e3 * (d["gen"]["wall"] - d["ttft"]["wall"]) / (a.gen - 1)})
a.out.write_text(json.dumps({"rounds": rounds, "summary": summary}, indent=1))
print(json.dumps(summary))
