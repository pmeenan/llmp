# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""CONC concurrent greedy requests of GEN tokens at DEPTH (each its own window of the IDs, stride
1531), a warm-up round and a measured round 3 s apart, so an nsys trace of the runtime ends in
one burst whose batched decode steps census.py reports.

    nsys_client_c.py --ids IDS.i32 --depth 1024 --gen 40 --conc 2 --out FILE   (under native.py serve)
"""
import argparse, json, os, pathlib, struct, threading, time, urllib.request

p = argparse.ArgumentParser()
p.add_argument("--ids", type=pathlib.Path, required=True)
p.add_argument("--depth", type=int, default=1024)
p.add_argument("--gen", type=int, default=40)
p.add_argument("--conc", type=int, default=2)
p.add_argument("--out", type=pathlib.Path, required=True)
a = p.parse_args()
raw = a.ids.read_bytes()
ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
rows = []


def one(kind, start):
    body = {"model": os.environ["LLMP_MODEL"], "prompt": ids[start:start + a.depth], "max_tokens": a.gen,
            "temperature": 0, "ignore_eos": True}
    t0 = time.perf_counter()
    req = urllib.request.Request(os.environ["LLMP_BASE"] + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    opener.open(req, timeout=600).read()
    rows.append({"depth": a.depth, "kind": kind, "start": start, "wall_s": time.perf_counter() - t0})


for r, kind in enumerate(("warmup", "measured")):
    time.sleep(3)
    ts = [threading.Thread(target=one, args=(kind, ((r * a.conc + c) * 1531) % (len(ids) - a.depth)))
          for c in range(a.conc)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    print(rows[-a.conc:], flush=True)
time.sleep(3)
a.out.write_text(json.dumps(rows, indent=1))
