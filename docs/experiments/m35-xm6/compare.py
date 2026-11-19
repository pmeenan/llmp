# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""XM6's A/B verdicts (README.md, prereg.json's e2e) from ab.sh's
<key>.<arm>.<rep>.json: per model and cell, each run's ms/step (median of its
gen rounds), A's and B's medians and ranges, B/A speed, the bound (A's range,
at most 2%), and whether every request's text is the same in both arms.

    compare.py DIR [--json OUT]
"""
import argparse, collections, json, pathlib, statistics

p = argparse.ArgumentParser()
p.add_argument("dir", type=pathlib.Path)
p.add_argument("--json")
a = p.parse_args()
runs = collections.defaultdict(lambda: collections.defaultdict(list))  # key -> arm -> [run]
for f in sorted(a.dir.glob("*.json")):
    key, arm, rep = f.name.removesuffix(".json").rsplit(".", 2)
    runs[key][arm].append(json.loads(f.read_text()))
out = {}
for key, arms in runs.items():
    cells = sorted({s["conc"] for r in arms["A"] for s in r["summary"]})
    for cell in cells:
        ms = {}
        for arm in ("A", "B"):
            ms[arm] = [statistics.median(s["ms_per_step"] for s in r["summary"] if s["conc"] == cell)
                       for r in arms[arm]]
        # Each request's text per gen round (request i of a round has the same
        # prompt and seed in every run): "same" when every run of both arms
        # gives one text; "within A" when A's own runs vary (a sampled wave's
        # tokens follow its composition, which arrival timing changes) and
        # each of B's texts is one A gave for that request.
        seen = {arm: collections.defaultdict(set) for arm in ("A", "B")}
        for arm in ("A", "B"):
            for r in arms[arm]:
                for rd in r["rounds"]:
                    if rd["conc"] == cell and rd["tag"].startswith("gen"):
                        for i, x in enumerate(rd["per"]):
                            seen[arm][(rd["tag"], i)].add(x[2])
        if all(len(seen["A"][k]) == 1 and seen["A"][k] == seen["B"][k] for k in seen["A"]):
            same = "same"
        elif all(seen["B"][k] <= seen["A"][k] for k in seen["A"]):
            same = "within A"
        else:
            same = "DIFFER"
        ma, mb = statistics.median(ms["A"]), statistics.median(ms["B"])
        rng = max(ms["A"]) - min(ms["A"])
        bound = min(rng, 0.02 * ma)
        row = {"A": [round(x, 3) for x in ms["A"]], "B": [round(x, 3) for x in ms["B"]],
               "speed": round(ma / mb, 4), "disjoint": max(ms["B"]) < min(ms["A"]) or min(ms["B"]) > max(ms["A"]),
               "within_bound": mb <= ma + bound, "texts_same": same}
        out[f"{key}/c{cell}"] = row
        print(f"{key:16} c{cell:3} A {ma:8.3f} [{min(ms['A']):.3f}, {max(ms['A']):.3f}]  B {mb:8.3f} "
              f"[{min(ms['B']):.3f}, {max(ms['B']):.3f}]  B/A speed {row['speed']:.3f}"
              f"{' disjoint' if row['disjoint'] else ''}  {'ok' if row['within_bound'] else 'SLOWER'}"
              f"  texts {same}")
if a.json:
    pathlib.Path(a.json).write_text(json.dumps(out, indent=1))
