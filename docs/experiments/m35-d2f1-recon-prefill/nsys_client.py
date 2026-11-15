#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""One warm-up and one measured 1-token request at each depth, 3 s apart, so an nsys trace of the
runtime splits into one kernel burst per request (nsys_summary.py).

    nsys_client.py --ids IDS.i32 --depths 512,8192 --out FILE     (under native.py serve)
"""
import argparse
import json
import os
import pathlib
import struct
import time
import urllib.request

p = argparse.ArgumentParser()
p.add_argument("--ids", type=pathlib.Path, required=True)
p.add_argument("--depths", default="512,8192")
p.add_argument("--out", type=pathlib.Path, required=True)
a = p.parse_args()
raw = a.ids.read_bytes()
ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
rows = []
for depth in (int(x) for x in a.depths.split(",")):
    for kind, start in (("warmup", 3000), ("measured", 0)):
        body = {"model": os.environ["LLMP_MODEL"], "prompt": ids[start:start + depth], "max_tokens": 1,
                "temperature": 0}
        time.sleep(3)
        t0 = time.perf_counter()
        req = urllib.request.Request(os.environ["LLMP_BASE"] + "/v1/completions",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        opener.open(req, timeout=600).read()
        rows.append({"depth": depth, "kind": kind, "wall_s": time.perf_counter() - t0})
        print(rows[-1], flush=True)
time.sleep(3)
a.out.write_text(json.dumps(rows, indent=1))
