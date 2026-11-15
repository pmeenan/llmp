#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""One warm-up and one measured greedy request of GEN tokens at DEPTH, 3 s apart, so an nsys
trace of the runtime ends in one burst whose last GEN - 1 steps are decode (decode_census.py).

    nsys_client.py --ids IDS.i32 --depth 1024 --gen 33 --out FILE     (under native.py serve)
"""
import argparse, json, os, pathlib, struct, time, urllib.request

p = argparse.ArgumentParser()
p.add_argument("--ids", type=pathlib.Path, required=True)
p.add_argument("--depth", type=int, default=1024)
p.add_argument("--gen", type=int, default=33)
p.add_argument("--out", type=pathlib.Path, required=True)
a = p.parse_args()
raw = a.ids.read_bytes()
ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
rows = []
for kind, start in (("warmup", 3000), ("measured", 0)):
    body = {"model": os.environ["LLMP_MODEL"], "prompt": ids[start:start + a.depth], "max_tokens": a.gen,
            "temperature": 0, "ignore_eos": True}
    time.sleep(3)
    t0 = time.perf_counter()
    req = urllib.request.Request(os.environ["LLMP_BASE"] + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    opener.open(req, timeout=600).read()
    rows.append({"depth": a.depth, "kind": kind, "wall_s": time.perf_counter() - t0})
    print(rows[-1], flush=True)
time.sleep(3)
a.out.write_text(json.dumps(rows, indent=1))
