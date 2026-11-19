# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Sequential long-prompt requests for a prefill census: REPEATS completions of DEPTH corpus IDs
each (a distinct slice per request, so no prefix is reused), GEN tokens each, against
$LLMP_BASE / $LLMP_MODEL (OpenAI completions). Writes each request's wall time to --out."""
import argparse, json, os, pathlib, struct, time, urllib.request

p = argparse.ArgumentParser()
p.add_argument("--ids", type=pathlib.Path, required=True)
p.add_argument("--depth", type=int, default=8192)
p.add_argument("--gen", type=int, default=2)
p.add_argument("--repeats", type=int, default=3)
p.add_argument("--out", type=pathlib.Path, required=True)
a = p.parse_args()
raw = a.ids.read_bytes()
ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))
walls = []
for r in range(a.repeats):
    body = {"model": os.environ["LLMP_MODEL"], "prompt": ids[r * a.depth:(r + 1) * a.depth],
            "max_tokens": a.gen, "temperature": 0, "ignore_eos": True}
    req = urllib.request.Request(os.environ["LLMP_BASE"] + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.monotonic()
    with urllib.request.urlopen(req, timeout=3600) as f:
        f.read()
    walls.append(time.monotonic() - t)
a.out.write_text(json.dumps({"depth": a.depth, "gen": a.gen, "walls_s": walls}))
