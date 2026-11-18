# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Summarizes the vector-form screen (llmp_decode_templates of a screening build whose
temporary LLMP_DIAGNOSTIC_VECTOR_OUTS="outs,depth" forced a form; not in the landed tree, README):
one table a format and row count, the vector form's median µs per shape and configuration
(outs,depth), plus the shape's other candidates (tiles, W4A4) from the default run.

    screen.py DIR     (DIR holds FORMAT-OUTS,DEPTH-rROWS.jsonl)
"""
import collections, json, pathlib, re, sys

d = pathlib.Path(sys.argv[1])
cells = collections.defaultdict(dict)  # (fmt, rows, shape) -> {label: (us, low, high)}
for f in sorted(d.glob("*.jsonl")):
    m = re.match(r"(\w+)-(\d,\d)-r(\d+)\.jsonl", f.name)
    if not m:
        continue
    fmt, cfg, rows = m.group(1), m.group(2), int(m.group(3))
    for line in f.read_text().splitlines():
        try:
            j = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "candidate" not in j or j["rows"] != rows:
            continue
        c = j["candidate"]
        label = f"vector {cfg}" if c.startswith("llmp.decode.vector.") else (c if cfg == "1,1" else None)
        if label:
            cells[(fmt, rows, j["shape"])].setdefault(label, (j["us"], j["low"], j["high"]))
for (fmt, rows, shape), arms in sorted(cells.items()):
    base = arms.get("vector 1,1", (None,))[0]
    parts = []
    for label, (us, lo, hi) in sorted(arms.items()):
        rel = f" {base / us:.3f}x" if base and label.startswith("vector") else ""
        parts.append(f"{label} {us:.1f} [{lo:.1f}-{hi:.1f}]{rel}")
    print(f"{fmt} r{rows} {shape}: " + "; ".join(parts))
