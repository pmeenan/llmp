#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Kernel time by name from an nsys sqlite export (F9a prefill diagnosis): kernels.py FILE.sqlite [TOP]."""
import sqlite3, sys
db = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
top = int(sys.argv[2]) if len(sys.argv) > 2 else 15
rows = db.execute("select s.value, count(*), sum(k.end-k.start) from CUPTI_ACTIVITY_KIND_KERNEL k "
                  "join StringIds s on s.id=k.demangledName group by s.value order by 3 desc limit ?", (top,)).fetchall()
total = db.execute("select sum(end-start) from CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
print(f"total kernel ms {total/1e6:.1f}")
for name, n, t in rows:
    print(f"{t/1e6:9.1f} ms {100*t/total:5.1f}% x{n:<6} {name[:110]}")
