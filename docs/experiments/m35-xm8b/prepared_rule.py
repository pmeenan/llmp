#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""XM8b: the prepared-input table (affine_tiles.h, prepared_kib_per_sm) by DevThresh's rule
(F11-2d's): per form (groups, offset, kind) and measured row count, the smallest measured size
(KiB of codes an SM) above the largest size at which the prepared input (`.tiles.prep`) did not
win over each block's own (`.tiles.inblock`): a win is a median at least 1.05x faster, or all of
>= 3 passes faster. A form's value is the largest of its formats' (AWQ, GPTQ and act-order GPTQ
share groups 1). Input: `llmp_decode_templates --case affine_decode --inputs` JSONL, one file a
pass. Usage: prepared_rule.py SMS FILES..."""
import collections
import json
import re
import statistics
import sys

FORM = {"awq": (1, False), "gptq": (1, False), "gptq.ao": (1, False), "mlx": (2, True),
        "mlx32": (4, True)}


def main():
    sms = int(sys.argv[1])
    cells = collections.defaultdict(lambda: collections.defaultdict(list))
    for path in sys.argv[2:]:
        seen = set()
        for line in open(path):
            if not line.startswith('{"template"'):
                continue
            r = json.loads(line)
            c = r["candidate"]
            arm = "own" if c.endswith(".tiles.inblock") else "prep" if c.endswith(".tiles.prep") else None
            fmt = r["template"].split(".", 1)[1]
            key = (fmt, r["shape"], r["rows"])
            if arm is None or (key, arm) in seen:
                continue
            seen.add((key, arm))
            cells[key][arm].append(r["us"])
    res = collections.defaultdict(lambda: collections.defaultdict(list))
    for (fmt, shape, rows), v in cells.items():
        own, prep = v["own"], v["prep"]
        if not own or not prep:
            continue
        k, n = map(int, re.search(r"K(\d+) N(\d+)", shape).groups())
        name = shape.split(" ")[0]
        glu = "gate_up" in name or "glu" in name
        kib = k * n // 2 * (2 if glu else 1) / 1024 / sms
        med = statistics.median(own) / statistics.median(prep)
        won = med >= 1.05 or (len(own) >= 3 and len(prep) >= 3 and max(prep) < min(own))
        kind = ("glu2" if fmt == "gptq.ao" else "glu") if glu else "plain"
        res[(FORM[fmt], kind, fmt)][rows].append((kib, name, med, won))
    forms = collections.defaultdict(dict)  # (form, kind) -> rows -> value (max over formats)
    for (form, kind, fmt), byrow in sorted(res.items()):
        line = []
        for r in sorted(byrow):
            cellsr = sorted(byrow[r])
            t = max((x[0] for x in cellsr if not x[3]), default=0)
            nxt = min((x for x in cellsr if x[0] > t), default=None)
            val = None if nxt is None else int(nxt[0])
            prev = forms[(form, kind)].get(r, 0)
            forms[(form, kind)][r] = None if val is None or prev is None else max(prev, val)
            line.append(f"{r}:{'never' if val is None else val}"
                        f"({nxt[1] if nxt else ''}; fail<= {t:.0f})")
        print(f"{fmt} groups {form[0]} {'offset' if form[1] else ''} {kind}: " + " ".join(line))
    print("table (rows 1-8, 16):")
    for (form, kind), byrow in sorted(forms.items()):
        vals = ["kAffineTilesNever" if byrow.get(r) is None else str(byrow[r])
                for r in [1, 2, 3, 4, 5, 6, 7, 8, 16]]
        print(f"  groups {form[0]} offset {form[1]} {kind}: {{{', '.join(vals)}}}")


if __name__ == "__main__":
    main()
