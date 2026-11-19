#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Q35-C8 tables.

    summarize.py quality D F17DIR    prereg.json's verdicts from quality.sh's cells under D
    summarize.py speed OUT KEY       a speed gate's rounds (gate.sh), median (range) by arm and cell
"""
import json
import pathlib
import statistics
import sys


def quality(d: pathlib.Path) -> int:
    ok = True
    print("| Key | Chunk | Metric | F32 to truth | F16 to truth | Ref. to truth | Ref. self-pair | Primary | F16 F17 verdict |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for f16 in sorted(d.glob("f16-c*/verdict-*.json")):
        chunk = f16.parent.name.split("-c")[1]
        key = f16.stem.removeprefix("verdict-")
        f32 = d / f"f32-c{chunk}" / f16.name
        if not f32.exists():
            print(f"| {key} | {chunk} | (no f32 cell) | | | | | | |")
            ok = False
            continue
        a, b = json.loads(f32.read_text()), json.loads(f16.read_text())
        cmp = f16.parent / f"compare-native-{key}-depth-vs-reference-{key}-depth.json"
        bound = json.loads(cmp.read_text()).get("pass") if cmp.exists() else None
        secondary = bool(bound) or b["pass"]
        for m in ("mean", "hard", "ppl"):
            primary = b["native"][m] <= a["native"][m] + b["reference_self_pair"][m]
            ok &= primary and secondary
            print(f"| {key} | {chunk} | {m} | {a['native'][m]:.5g} | {b['native'][m]:.5g} | "
                  f"{b['reference'][m]:.5g} | {b['reference_self_pair'][m]:.5g} | "
                  f"{'pass' if primary else 'FAIL'} | "
                  f"{'bound' if bound else ('truth' if b['pass'] else 'FAIL')} |")
    print(f"\nall cells: {'pass' if ok else 'FAIL'}")
    return 0 if ok else 1


def speed(out: pathlib.Path, key: str) -> int:
    arms: dict = {}
    for f in sorted(out.glob(f"{key}-*-*.json")):
        _, arm, rnd = f.stem.rsplit("-", 2)
        cells = json.loads(f.read_text())["result"]["cells"]
        for c in cells:
            arms.setdefault(arm, {}).setdefault(c["cell"], []).append(c["decode_tok_s"])
    print(f"| Arm | " + " | ".join(f"C{c}" for c in (1, 2, 4)) + " |")
    print("| --- | --- | --- | --- |")
    for arm, cells in arms.items():
        row = [f"{statistics.median(v):.2f} ({min(v):.2f}-{max(v):.2f})" for _, v in sorted(cells.items())]
        print(f"| {arm} | " + " | ".join(row) + " |")
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "quality":
        raise SystemExit(quality(pathlib.Path(sys.argv[2])))
    raise SystemExit(speed(pathlib.Path(sys.argv[2]), sys.argv[3]))
