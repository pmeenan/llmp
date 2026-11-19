# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""XM6's census aggregates (README.md): per model and round, the head
product's time and rate, argmax's, the sampler's and the step's kernel sum,
from run.sh's <key>.kernels.json and <key>.client.json.

    summarize.py DIR [--json OUT]
"""
import argparse, json, pathlib, statistics

# The head weight's bytes (the artifact's head group, or the tied embedding
# table's tensor bytes for the tied heads).
HEAD_BYTES = {"llama1b": 215_470_080, "gptoss20b": 615_341_056, "glm47flash": 337_027_072,
              "gemma26-mxfp4": 784_334_848, "q38-27b-q4km": 1_042_964_480,
              "q38-27b-nvfp4": 715_182_336, "q38-27b-exl3-4": 954_076_416}
p = argparse.ArgumentParser()
p.add_argument("dir", type=pathlib.Path)
p.add_argument("--json")
a = p.parse_args()
out = {}
for f in sorted(a.dir.glob("*.kernels.json")):
    key = f.name.removesuffix(".kernels.json")
    d = json.loads(f.read_text())
    client = {s["conc"]: s["ms_per_step"] for s in json.loads((a.dir / f"{key}.client.json").read_text())["summary"]}
    for cell, v in d.items():
        t = v["tail"]
        head = max((x for x in t if not x[0].startswith("[")), key=lambda x: x[1])
        # A head split over kernels (a scale relayout before its GEMM) counts both.
        extra = [x for x in t if "SplitScalesToAtoms" in x[0] and "g5x" in x[0]]
        pick = lambda name: [x[1:] for x in t if name in x[0]]
        row = {"client_ms_step": round(client.get(cell[1:], 0), 3), "kernel_sum_us": v["kernel_sum_us"],
               "head_kernel": head[0].split("<")[0][-40:], "head_us": head[1],
               "head_gbs": round(HEAD_BYTES.get(key, 0) / (head[1] * 1e3), 1) if key in HEAD_BYTES else None,
               "head_scale_relayout_us": extra[0][1] if extra else 0,
               "argmax_us": pick("Argmax"), "sample_us": pick("SampleRows"),
               "softcap_us": round(sum(x[1] for x in t if "tanh" in x[0] or "scale_f32" in x[0]), 2),
               "d2h_bytes": v["d2h_bytes"]}
        out[f"{key}/{cell}"] = row
        print(key, cell, json.dumps(row))
if a.json:
    pathlib.Path(a.json).write_text(json.dumps(out, indent=1))
