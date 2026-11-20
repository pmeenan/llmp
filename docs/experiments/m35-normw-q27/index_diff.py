#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""index_diff.py OLD_ARTIFACT NEW_ARTIFACT: resources whose name, format or byte count differ
between two sealed artifacts (index.json), grouped by name pattern; the layers' common names."""
import collections, json, pathlib, re, sys
def load(p):
    d = json.loads((pathlib.Path(p) / "index.json").read_text())
    return {(r["name"], r.get("part", "data")): r for r in d["resources"]}
a, b = load(sys.argv[1]), load(sys.argv[2])
print("resources old", len(a), "new", len(b), "only-old", len(a.keys() - b.keys()), "only-new", len(b.keys() - a.keys()))
c = collections.Counter()
for k in sorted(a.keys() & b.keys()):
    x, y = a[k], b[k]
    if x["format"] != y["format"] or x["bytes"] != y["bytes"]:
        c[(re.sub(r"\d+", "N", k[0]), k[1], x["format"]["encoding"], y["format"]["encoding"], x["bytes"], y["bytes"])] += 1
for k, v in sorted(c.items()):
    print(v, *k)
print("differing resources:", sum(c.values()))
