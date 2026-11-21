# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Q35-C9's operator screen (README.md): median us per shape and row count.

    screen.py DIR

DIR holds f<outs><depth>.jsonl (llmp_decode_templates --case nvfp4_ggml with a screening
build's LLMP_DIAGNOSTIC_VECTOR_OUTS=outs,depth forcing the GGML NVFP4 vector form at 2 and 4
rows; 11 VectorKernel, 12 the pipelined one), default.jsonl (the build's own choice) and
grouped.jsonl (--case grouped_vector: the tiles against the forced vector form)."""
import collections, json, pathlib, sys

d = pathlib.Path(sys.argv[1])
cells = collections.defaultdict(dict)
for f in sorted(d.glob("*.jsonl")):
    for line in f.read_text().splitlines():
        try:
            j = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "candidate" not in j:
            continue
        label = f.stem if f.stem != "grouped" else j["candidate"].rsplit(".", 1)[-1]
        cells[(j["template"], j["shape"], j["rows"])][label] = j["us"]
for (tmpl, shape, rows), arms in sorted(cells.items()):
    base = arms.get("f11") or arms.get("split")
    text = "  ".join(f"{k} {v:.1f}" for k, v in sorted(arms.items()))
    best = min(arms.items(), key=lambda kv: kv[1])
    ratio = f"best {best[0]} {base / best[1]:.2f}x" if base else ""
    print(f"{tmpl:15} {shape:42} r{rows:<2} {text}  {ratio}")
