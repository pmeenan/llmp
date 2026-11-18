#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""MLA-MHA's decode plan diff (README.md section 4): from two plans.sh runs' chat.log, each
installed plan's phase and rows and its selected implementations in order; prints whether the
decode plans (phase 1, any rows) of A and B select the same implementations, and the prefill
attention kernels of each.

    plan_diff.py A/chat.log B/chat.log
"""
import collections
import json
import sys


def plans(path):
    out = collections.defaultdict(list)
    key = None
    for line in open(path, encoding="utf-8", errors="replace"):
        at = line.find("{")
        if "debug plan" not in line or at < 0:
            continue
        try:
            record = json.loads(line[at:])
        except json.JSONDecodeError:
            continue
        if record.get("kind") == "installed_plan":
            key = (record["phase"], record["rows"], record["id"])
        elif record.get("kind") == "selection" and key is not None:
            out[key].append(record["implementation"])
    return out


a, b = plans(sys.argv[1]), plans(sys.argv[2])
def decode(p):
    return sorted((k[1], tuple(v)) for k, v in p.items() if k[0] == 1)
da, db = decode(a), decode(b)
print(f"decode plans: A {len(da)}, B {len(db)}, identical implementations: {da == db}")
for name, p in (("A", a), ("B", b)):
    attn = collections.Counter(i for k, v in p.items() if k[0] == 0 for i in v if "flash_attn" in i)
    print(f"{name} prefill attention: {dict(attn)}")
