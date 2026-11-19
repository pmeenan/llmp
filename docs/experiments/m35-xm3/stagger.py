# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""XM3's end-to-end client (README.md, "Decode lookahead"): greedy literal
completions against $LLMP_BASE whose compositions change mid-run.

    stagger.py --out FILE [--cells 1,2,4] [--rounds 4] [--gen 64] [--seed 1]

Per cell C, a warm-up round (512-token prompts, not counted), then --rounds
rounds of C concurrent requests, request i with max_tokens gen * (i + 1) / C
(so replies end one after another and the wave's owners change) and a prompt
of a seeded length in [256, 3072) (new positions and read classes each round),
then two "steady" rounds that repeat the last round's lengths and budgets
(new prompts: the second runs on shapes the first planned and recorded). Every
request has its own pseudo-random prompt IDs in [100, 20000), seeded, so both
arms of an A/B send the same requests; each reply's text is kept so the arms'
outputs can be compared (bit-identical at a fixed composition: C1).
"""
import argparse, json, os, pathlib, random, threading, time, urllib.request

p = argparse.ArgumentParser()
p.add_argument("--out", type=pathlib.Path, required=True)
p.add_argument("--cells", default="1,2,4")
p.add_argument("--rounds", type=int, default=4)
p.add_argument("--gen", type=int, default=64)
p.add_argument("--seed", type=int, default=1)
a = p.parse_args()
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
seed = [a.seed * 100000]


def prompt(n):
    seed[0] += 1
    r = random.Random(seed[0])
    return [r.randrange(100, 20000) for _ in range(n)]


def one(ids, gen, out, i):
    body = {"model": os.environ["LLMP_MODEL"], "prompt": ids, "max_tokens": gen,
            "temperature": 0, "ignore_eos": True}
    req = urllib.request.Request(os.environ["LLMP_BASE"] + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    d = json.loads(opener.open(req, timeout=900).read())
    out[i] = {"s": time.perf_counter() - t0, "tokens": d.get("usage", {}).get("completion_tokens"),
              "text": d["choices"][0]["text"]}


def burst(depths, gens):
    out = [None] * len(depths)
    # Prompts drawn before the threads start: the same IDs per request whatever the timing.
    ids = [prompt(n) for n in depths]
    th = [threading.Thread(target=one, args=(ids[i], gens[i], out, i)) for i in range(len(depths))]
    t0 = time.perf_counter()
    for t in th:
        t.start()
    for t in th:
        t.join()
    wall = time.perf_counter() - t0
    time.sleep(1.0)
    return {"depths": depths, "gens": gens, "wall": wall, "per": out}


rounds = []
rng = random.Random(a.seed)
for c in [int(x) for x in a.cells.split(",") if x]:
    gens = [a.gen * (i + 1) // c for i in range(c)]
    r = burst([512] * c, gens); r.update(conc=c, tag="warm"); rounds.append(r)
    depths = None
    for k in range(a.rounds):
        depths = [rng.randrange(256, 3072) for _ in range(c)]
        r = burst(depths, gens); r.update(conc=c, tag="gen"); rounds.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "per"}), flush=True)
    for k in range(2):
        r = burst(depths, gens); r.update(conc=c, tag=f"steady{k}"); rounds.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "per"}), flush=True)
summary = []
for c in sorted({r["conc"] for r in rounds}):
    rs = [r for r in rounds if r["conc"] == c]
    gen = [r for r in rs if r["tag"] == "gen"]
    summary.append({"conc": c, "gen_wall": sum(r["wall"] for r in gen),
                    "gen_tokens": sum(sum(x["tokens"] or 0 for x in r["per"]) for r in gen),
                    "steady0": next(r["wall"] for r in rs if r["tag"] == "steady0"),
                    "steady1": next(r["wall"] for r in rs if r["tag"] == "steady1")})
a.out.write_text(json.dumps({"rounds": rounds, "summary": summary}, indent=1))
print(json.dumps(summary))
