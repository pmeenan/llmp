# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""GPU kernel time of an nsys SQLite export, grouped by kernel name (GLM-MX, README.md).

    kernels.py TRACE.sqlite [--prefills N] [--top K]

Sums every kernel's duration by its short (demangled base) name and prints the total
and the per-prefill share (divided by N, the capture's prefills), largest first.
"""
import argparse
import re
import sqlite3


def short(name):
    base = re.sub(r"\(.*$", "", name)
    base = re.sub(r"^void ", "", base)
    return base[:160]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--prefills", type=int, default=1)
    p.add_argument("--top", type=int, default=60)
    a = p.parse_args()
    db = sqlite3.connect(a.trace)
    rows = db.execute(
        "SELECT s.value, k.end - k.start, k.gridX * k.gridY * k.gridZ FROM CUPTI_ACTIVITY_KIND_KERNEL k "
        "JOIN StringIds s ON s.id = k.demangledName").fetchall()
    total = {}
    count = {}
    for name, ns, _ in rows:
        n = short(name)
        total[n] = total.get(n, 0) + ns
        count[n] = count.get(n, 0) + 1
    grand = sum(total.values())
    print(f"kernels {len(rows)}  GPU time {grand / 1e6:.1f} ms  per prefill {grand / 1e6 / a.prefills:.1f} ms")
    for n, ns in sorted(total.items(), key=lambda kv: -kv[1])[:a.top]:
        print(f"{ns / 1e6 / a.prefills:9.2f} ms  {100 * ns / grand:5.1f}%  {count[n] // a.prefills:6d}  {n}")


main()
