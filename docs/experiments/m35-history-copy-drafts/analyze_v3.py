#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Applies prereg_drafterless_v3.json to the v3 arms.

    analyze_v3.py DIR   # DIR holds v3-{cap,bench,salt}-<model>-<arm>/ (run.py --out directories)
"""
import json
import math
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
W = (1, 2, 4)


def jl(path):
    return json.loads((root / path).read_text())


def exactness(model, arm):
    plain = {p["id"]: p for p in jl(f"v3-cap-{model}-plain/tops.json")}
    other = {p["id"]: p for p in jl(f"v3-cap-{model}-{arm}/tops.json")}
    n_max, partings, bad, equal = 0.0, [], [], 0
    for k, p in plain.items():
        a, b = p["tokens"], other[k]["tokens"]
        n = min(len(a), len(b))
        pos = next((i for i in range(n) if a[i] != b[i]), None)
        end = n if pos is None else pos
        for i in range(end):
            n_max = max(n_max, abs(p["token_logprobs"][i] - other[k]["token_logprobs"][i]))
        if pos is None and len(a) == len(b):
            equal += 1
        else:
            pos = pos if pos is not None else n
            top = sorted(p["top"][pos].items(), key=lambda kv: -kv[1]) if pos < len(p["top"]) else []
            margin = top[0][1] - top[1][1] if len(top) > 1 else float("inf")
            second = top[1][0] if len(top) > 1 else None
            partings.append((k, pos, margin, pos < len(b) and str(b[pos]) == second))
    ok_t = all(m <= 2 * n_max and s for _, _, m, s in partings)
    return equal, partings, n_max, ok_t


def agg(arm, w, kind="bench", model=None):
    d = jl(f"v3-{kind}-{model}-{arm}/bench.json")
    c = next(c for c in d["cells"] if c["width"] == w)
    r = c["per_request_decode_tps"]
    return w * sum(r) / len(r) if r else 0.0


def ttft(arm, w, model):
    d = jl(f"v3-salt-{model}-{arm}/bench.json")
    c = next(c for c in d["cells"] if c["width"] == w)
    f = [r["first"] for r in c["requests"] if r.get("first")]
    return sum(f) / len(f) if f else float("nan")


overall = {}
for model in ("llama32", "qwen25"):
    print(f"==== {model}")
    peq = jl(f"v3-cap-{model}-plain_b/tops.json")
    pl = jl(f"v3-cap-{model}-plain/tops.json")
    plain_b_equal = all(a["tokens"] == b["tokens"] for a, b in zip(pl, peq))
    print("A. plain_b equals plain:", plain_b_equal)
    A = {}
    for arm in ("h3", "h7"):
        equal, partings, n, ok_t = exactness(model, arm)
        A[arm] = plain_b_equal and n <= 0.25 and ok_t
        print(f"  {arm}: equal {equal}/60, parted {len(partings)}, N={n:.3f} (<=0.25: {n <= 0.25}), "
              f"all first partings within 2N and plain's 2nd: {ok_t}"
              f" (max parting margin {max([m for _, _, m, _ in partings] or [0]):.3f}) => {'PASS' if A[arm] else 'FAIL'}")
    nz = max(abs(agg("plain_b", w, model=model) / agg("plain", w, model=model) - 1) for w in W)
    B = {}
    for arm in ("h3", "h7", "h7_split"):
        r = {w: agg(arm, w, model=model) / agg("plain", w, model=model) for w in W}
        gm = math.exp(sum(math.log(v) for v in r.values()) / 3)
        B[arm] = (all(v >= 0.98 for v in r.values()) and gm >= 1.05 and gm >= 1 + 2 * nz)
        print(f"B. {arm}/plain:", {w: round(v, 3) for w, v in r.items()}, "geomean", round(gm, 3),
              "=>", "PASS" if B[arm] else "FAIL", f"(self-variance {nz:.3f})")
    s2 = {w: agg("h7", w, model=model) / agg("h7_split", w, model=model) for w in (2, 4)}
    s2gm = math.sqrt(s2[2] * s2[4])
    S2 = all(v >= 0.98 for v in s2.values()) and s2gm >= 1.0
    print("S2. h7 (one wave) / h7_split:", {w: round(v, 3) for w, v in s2.items()}, "geomean", round(s2gm, 3), "=> single", "adopted" if S2 else "NOT adopted")
    C = {w: ttft("h7", w, model) / ttft("plain", w, model) for w in (2, 4)}
    Cok = all(v <= 1.05 for v in C.values())
    print("C. uncached first-chunk time h7/plain:", {w: round(v, 3) for w, v in C.items()}, "=>", "PASS" if Cok else "FAIL")
    overall[model] = (A["h7"], B["h7"], Cok, S2)
print("D. default 7 on the dense recipe:",
      all(a and b and c for a, b, c, _ in overall.values()), overall)
