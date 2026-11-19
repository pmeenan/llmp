#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""XM8b screen summary (prereg.json "screen"): per format, shape and row count, each arm's
production choice ('.rows') and its fastest forced tile form (us), from screen.sh's
ARM-ONLY.jsonl files. Usage: screen.py DIR [ARM...]."""
import json, pathlib, re, sys


def main():
    d = pathlib.Path(sys.argv[1])
    arms = sys.argv[2:] or ["two_part", "one_part", "one_part_nt2"]
    t = {}  # (fmt, shape, rows) -> {arm: {candidate: (us, lo, hi)}}
    gb = {}
    for arm in arms:
        for f in sorted(d.glob(f"{arm}-*.jsonl")):
            for line in f.read_text().splitlines():
                if not line.startswith("{"):
                    continue
                j = json.loads(line)
                if "candidate" not in j or not j["template"].startswith("affine_decode."):
                    continue
                m = re.match(r"(\S+) K(\d+) N(\d+) bytes (\d+)", j["shape"])
                key = (j["template"].split(".", 1)[1], m.group(1), j["rows"])
                gb[key] = int(m.group(4))
                c = j["candidate"].rsplit(".split", 1)[1] or ".auto"
                t.setdefault(key, {}).setdefault(arm, {}).setdefault(c, (j["us"], j["low"], j["high"]))
    print("format shape rows " + " ".join(f"{a}.rows {a}.best" for a in arms) + " GB/s(best arm .rows)")
    for key in sorted(t):
        cells = []
        best_rows = None
        for a in arms:
            c = t[key].get(a, {})
            r = c.get(".rows")
            tiles = [v[0] for k, v in c.items() if k.startswith(".tiles")]
            cells.append(f"{r[0]:.1f}" if r else "-")
            cells.append(f"{min(tiles):.1f}" if tiles else "-")
            if r and (best_rows is None or r[0] < best_rows):
                best_rows = r[0]
        rate = f"{gb[key] / best_rows / 1e3:.0f}" if best_rows else "-"
        print(f"{key[0]} {key[1]} {key[2]} " + " ".join(cells) + f" {rate}")


if __name__ == "__main__":
    main()
