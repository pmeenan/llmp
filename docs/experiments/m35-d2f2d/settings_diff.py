#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Diffs run.sh settings main|new output setting by setting, values and basis strings."""
import json, os, sys
out = os.path.expanduser("~/.local/share/llmp/d2f2d/out")
def flat(o, p=""):
    if isinstance(o, dict):
        for k, v in o.items(): yield from flat(v, f"{p}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o): yield from flat(v, f"{p}[{i}]")
    else: yield p, o
n = 0
for v in ("default", "32k", "g41"):
    a = dict(flat(json.load(open(f"{out}/settings-main-{v}.json"))))
    b = dict(flat(json.load(open(f"{out}/settings-new-{v}.json"))))
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            n += 1; print(f"{v} {k}: {a.get(k)!r} -> {b.get(k)!r}")
print(f"{n} differences")
