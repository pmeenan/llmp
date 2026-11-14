# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""K2's operator-level judge (prereg.json): precision and speed, old vs new.

  judge.py precision OLD.jsonl NEW.jsonl
  judge.py speed OLD.jsonl NEW.jsonl
"""
import json
import sys


def load(path):
    rows = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            rows[(r["case"], r.get("data", ""), r["cells"], r["rows"])] = r
    return rows


def precision(old, new):
    ok = True
    for key in sorted(new):
        n, o = new[key], old.get(key)
        if o is None:
            print("missing old", key)
            ok = False
            continue
        nr, orr = n["device"]["rel_rms"], o["device"]["rel_rms"]
        floor = n["f16_operand_floor"]["rel_rms"]
        good = n["device"]["nonfinite"] == 0 and (nr <= 1.10 * orr or nr <= 2 * floor)
        ok &= good
        print(f"{'pass' if good else 'FAIL'} {key[0]:16} {key[1]:8} {key[2]:7} "
              f"old {orr:.3e} ({o['implementation']}) new {nr:.3e} ({n['implementation']}) "
              f"floor {floor:.3e} new/old {nr / orr:.3f}")
    return ok


def speed(old, new):
    ok = True
    for key in sorted(new):
        n, o = new[key], old.get(key)
        if o is None:
            continue
        ratio = n["median_ms"] / o["median_ms"]
        good = ratio <= 1.10
        ok &= good
        print(f"{'pass' if good else 'FAIL'} {key[0]:16} cells {key[2]:6} rows {key[3]:4} "
              f"old {o['median_ms']:.3f} ms ({o['implementation']}) new {n['median_ms']:.3f} ms "
              f"({n['implementation']}) new/old {ratio:.3f}")
    return ok


if __name__ == "__main__":
    mode, a, b = sys.argv[1:4]
    sys.exit(0 if (precision if mode == "precision" else speed)(load(a), load(b)) else 1)
