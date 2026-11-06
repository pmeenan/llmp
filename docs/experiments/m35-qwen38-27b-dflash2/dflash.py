#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""The DFlash2 drafter's teacher-forced D-gate files (README.md).

    dflash.py ids --ids IDS.i32 --out DIR
        ids-short.i32 (F1's first 1,024 IDs) and ids-depth.i32 (the first 9,216).
    dflash.py wrap --rows ROWS.jsonl --ids IDS.i32 --settings STDOUT --engine NAME
                   --engine-pin PIN --checkpoint REPO@REV/FILE [--image IMAGE@DIGEST]
                   --driver SOURCE... --out DUMP.jsonl
        A dumper's rows (tools/reference/dflash_logits.cc, or the native harness
        benchmarks/dflash_teacher_forced.cc: document = block depth - 1, position =
        the scored ID's) as an llmp-logits/1 dump (tools/reference/logits.py's
        DumpWriter), its prompts_sha256 the IDs file's; the settings are the
        dumper's last stdout line.
    dflash.py walk --candidate WALK.jsonl --reference WALK.jsonl --bounds BOUNDS.json
                   [--report OUT.json]
        The selector walks of the same anchors (each row's chosen token; the
        reference's also its candidates and the realized scores of its chosen
        predecessor): per anchor the depth at which the two walks first part
        (none: equal). A parting is a near tie when the reference's realized score
        of its own token minus its score of the candidate's token is within
        near_tie (the candidate's token among its candidates), else hard; rows
        after a parting are not compared (they condition on another token).
        Bounds (llmp-dflash-walk-bounds/1): max_hard_partings, near_tie. Exit 0
        every bound holds, 1 one fails.
    dflash.py depths --candidate DUMP --reference DUMP
        logits.py's comparison per block depth (each document alone), for the report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import struct
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tools" / "reference"))
import logits as lg  # noqa: E402

WALK_BOUNDS = "llmp-dflash-walk-bounds/1"
WALK_KEYS = ("max_hard_partings", "near_tie")


# The long phases (prereg-long.json): the first D of F1's 207,836 corpus IDs.
LONG = {"long32k": 32768, "long128k": 131072, "long192k": 196608}
# prereg-long262k.json's phase: the trained context less the native harness's
# 256 cells of room, the corpus repeated past its 207,836 IDs (F1's long run).
LONG262 = {"long262k": 261888}


def repeated(values, count: int) -> list[int]:
    return [values[i % len(values)] for i in range(count)]


def ids(args) -> int:
    raw = args.ids.read_bytes()
    values = struct.unpack(f"<{len(raw) // 4}i", raw)
    args.out.mkdir(parents=True, exist_ok=True)
    phases = ((("short", 1024), ("depth", 9216)) if not args.long else
              tuple(LONG262.items()) if args.repeat else tuple(LONG.items()))
    for name, count in phases:
        if count > len(values) and not args.repeat:
            raise SystemExit(f"{name}: {count} IDs of {len(values)}")
        values = repeated(values, max(count, len(values))) if args.repeat else values
        path = args.out / f"ids-{name}.i32"
        path.write_bytes(struct.pack(f"<{count}i", *values[:count]))
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path)
    return 0


def long_prompts(args) -> int:
    """spec.py's prompts for prereg-long.json: one C1 prompt a depth (the first D - 1,024
    corpus IDs, room for the generation) and twelve 8,192-ID windows (stride 16,384) for
    C8 and C12 at a 16,384 context."""
    raw = args.ids.read_bytes()
    values = list(struct.unpack(f"<{len(raw) // 4}i", raw))
    args.out.mkdir(parents=True, exist_ok=True)
    if args.repeat:  # the 262K phase alone: the trained context less the generation's room
        items = [{"id": "long262k-0", "set": "corpus", "ids": repeated(values, 262144 - 1024)}]
        path = args.out / "prompts-c1-long262k.json"
        path.write_text(json.dumps({"format": "llmp-p2a-spec-prompts/1",
                                    "source": "F1 ids repeated (prereg-long262k.json)",
                                    "prompts": items}) + "\n")
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path, [len(items[0]["ids"])])
        return 0
    sets = {f"c1-{name}": [{"id": f"{name}-0", "set": "corpus", "ids": values[:count - 1024]}]
            for name, count in LONG.items()}
    sets["c8-16k"] = [{"id": f"w{i}", "set": "corpus", "ids": values[i * 16384:i * 16384 + 8192]}
                      for i in range(12)]
    for name, items in sets.items():
        path = args.out / f"prompts-{name}.json"
        path.write_text(json.dumps({"format": "llmp-p2a-spec-prompts/1",
                                    "source": "F1 ids (prereg-long.json)",
                                    "prompts": items}) + "\n")
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path,
              [len(x["ids"]) for x in items])
    return 0


def wrap(args) -> int:
    prompts_sha = hashlib.sha256(args.ids.read_bytes()).hexdigest()
    settings = json.loads(args.settings.read_text().strip().splitlines()[-1])
    w = lg.DumpWriter(args.out, engine=args.engine, engine_pin=args.engine_pin,
                      checkpoint=args.checkpoint, image=args.image, top_k=20,
                      prompts_sha256=prompts_sha, settings=settings,
                      drivers=[__file__, *args.driver])
    try:
        rows = [json.loads(line) for line in args.rows.open()]
        rows.sort(key=lambda r: (r["document"], r["position"]))
        for r in rows:
            w.row(r["document"], r["position"], r["target"], r["target_logprob"],
                  [(i, v) for i, v in r["top"]])
    finally:
        w.close()
    print(len(rows), "rows")
    return 0


def load_walks(path: pathlib.Path) -> dict[int, list[dict]]:
    out = {}
    for line in path.open():
        w = json.loads(line)
        if w["anchor"] in out:
            raise lg.Refused(f"{path}: anchor {w['anchor']} twice")
        out[w["anchor"]] = w["rows"]
    return out


def walk(args) -> int:
    raw = args.bounds.read_bytes()
    bounds = json.loads(raw)
    if bounds.get("format") != WALK_BOUNDS or not bounds.get("bounds") or \
            set(bounds["bounds"]) - set(WALK_KEYS):
        print(f"{args.bounds}: not {WALK_BOUNDS}", file=sys.stderr)
        return 2
    b = bounds["bounds"]
    cand, ref = load_walks(args.candidate), load_walks(args.reference)
    if set(cand) != set(ref):
        print("different anchors", file=sys.stderr)
        return 2
    near_tie = b.get("near_tie", 0.5)
    equal = near = hard = 0
    parted_at = {}
    hard_examples = []
    for anchor in sorted(cand):
        c_rows, r_rows = cand[anchor], ref[anchor]
        if len(c_rows) != len(r_rows):
            print(f"anchor {anchor}: walks of other lengths", file=sys.stderr)
            return 2
        part = None
        for d, (c, r) in enumerate(zip(c_rows, r_rows)):
            if c["token"] == r["token"]:
                continue
            part = d
            rs = dict(zip(r["candidates"], r["scores"]))
            gap = rs[r["token"]] - rs[c["token"]] if c["token"] in rs else math.inf
            if gap <= near_tie:
                near += 1
            else:
                hard += 1
                if len(hard_examples) < 10:
                    hard_examples.append({"anchor": anchor, "depth": d + 1, "candidate": c["token"],
                                          "reference": r["token"],
                                          "reference_gap": None if math.isinf(gap) else gap})
            break
        key = str(part + 1 if part is not None else 0)
        parted_at[key] = parted_at.get(key, 0) + 1
        if part is None:
            equal += 1
    result = {"anchors": len(cand), "equal_walks": equal, "near_tie_partings": near,
              "hard_partings": hard, "parted_at_depth": dict(sorted(parted_at.items())),
              "hard_examples": hard_examples}
    checks = []
    if "max_hard_partings" in b:
        checks.append({"bound": "max_hard_partings", "value": hard,
                       "limit": b["max_hard_partings"], "pass": hard <= b["max_hard_partings"]})
    report = {"format": "llmp-dflash-walk-compare/1", "bounds": b,
              "bounds_sha256": hashlib.sha256(raw).hexdigest(),
              "candidate": str(args.candidate), "reference": str(args.reference),
              "result": result, "checks": checks, "pass": all(c["pass"] for c in checks)}
    print(json.dumps(report, indent=1))
    if args.report:
        args.report.write_text(json.dumps(report, indent=1) + "\n")
    return 0 if report["pass"] else 1


def depths(args) -> int:
    cand, ref = lg.Dump(str(args.candidate)), lg.Dump(str(args.reference))
    docs = sorted({k[0] for k in ref.rows})
    out = []
    for d in docs:
        c, r = lg.Dump.__new__(lg.Dump), lg.Dump.__new__(lg.Dump)
        for dump, src in ((c, cand), (r, ref)):
            dump.path, dump.header = src.path, src.header
            dump.sha256 = src.sha256 + f":{d}"
            dump.rows = {k: v for k, v in src.rows.items() if k[0] == d}
        res = lg.compare(c, r, 0.5)
        out.append({"depth": d + 1, **{k: res[k] for k in (
            "targets", "ppl_delta_pct", "mean_abs_nll_diff", "max_abs_nll_diff", "top1_agreement",
            "near_tie_mismatches", "hard_mismatches", "topk_overlap")},
            "candidate_ppl": res["candidate"]["ppl"], "reference_ppl": res["reference"]["ppl"]})
    print(json.dumps(out, indent=1))
    return 0


def truth_stats(rows_path: pathlib.Path, walk_path: pathlib.Path, ids_path: pathlib.Path) -> dict:
    """Quality against the true tokens (prereg-long262k-v2.json): perplexity of the true next
    IDs, overall and per depth (a row's document is its depth less one), and the walks'
    accepted prefix (how many of a walk's leading tokens equal the true IDs after its anchor)."""
    raw = ids_path.read_bytes()
    ids = struct.unpack(f"<{len(raw) // 4}i", raw)
    nll: dict[int, list[float]] = {}
    for line in rows_path.open():
        r = json.loads(line)
        if r["target"] != ids[r["position"]]:
            raise SystemExit(f"{rows_path}: a row's target is not the ID at its position")
        nll.setdefault(r["document"] + 1, []).append(-r["target_logprob"])
    every = [x for v in nll.values() for x in v]
    ppl = {"all": math.exp(sum(every) / len(every))}
    ppl.update({str(d): math.exp(sum(v) / len(v)) for d, v in sorted(nll.items())})
    prefixes = []
    for anchor, walk_rows in sorted(load_walks(walk_path).items()):
        k = 0
        for i, row in enumerate(walk_rows, start=1):
            if anchor + i >= len(ids) or row["token"] != ids[anchor + i]:
                break
            k += 1
        prefixes.append(k)
    return {"targets": len(every), "anchors": len(prefixes), "ppl": ppl,
            "accepted_prefix": sum(prefixes) / len(prefixes)}


def quality(args) -> int:
    gov = truth_stats(args.governing[0], args.governing[1], args.ids)
    if args.variance:
        # Bounds from the reference's own spread (written before the native run).
        pairs = [truth_stats(pathlib.Path(r), pathlib.Path(w), args.ids)
                 for r, w in zip(args.variance[::2], args.variance[1::2])]
        bounds = {"ppl_change_pct": {}, "accepted_prefix_change": None}
        for key in gov["ppl"]:
            worst = max(abs(v["ppl"][key] / gov["ppl"][key] - 1) * 100 for v in pairs)
            bounds["ppl_change_pct"][key] = {"reference_worst": worst,
                                             "bound": max(args.floor_pct, 1.25 * worst)}
        worst = max(abs(v["accepted_prefix"] - gov["accepted_prefix"]) for v in pairs)
        bounds["accepted_prefix_change"] = {"reference_worst": worst,
                                            "bound": max(args.floor_prefix, 1.25 * worst)}
        out = {"format": "llmp-dflash-quality-bounds/1", "governing": gov,
               "variance": pairs, "bounds": bounds}
        args.out.write_text(json.dumps(out, indent=1) + "\n")
        print(json.dumps(out["bounds"], indent=1))
        return 0
    raw = args.bounds.read_bytes()
    b = json.loads(raw)["bounds"]
    cand = truth_stats(args.candidate[0], args.candidate[1], args.ids)
    checks = []
    for key, v in b["ppl_change_pct"].items():
        change = (cand["ppl"][key] / gov["ppl"][key] - 1) * 100
        checks.append({"bound": f"ppl_change_pct[{key}]", "value": change, "limit": v["bound"],
                       "pass": abs(change) <= v["bound"]})
    change = cand["accepted_prefix"] - gov["accepted_prefix"]
    checks.append({"bound": "accepted_prefix_change", "value": change,
                   "limit": b["accepted_prefix_change"]["bound"],
                   "pass": abs(change) <= b["accepted_prefix_change"]["bound"]})
    report = {"format": "llmp-dflash-quality-compare/1",
              "bounds_sha256": hashlib.sha256(raw).hexdigest(), "governing": gov,
              "candidate": cand, "checks": checks, "pass": all(c["pass"] for c in checks)}
    print(json.dumps(report, indent=1))
    if args.report:
        args.report.write_text(json.dumps(report, indent=1) + "\n")
    return 0 if report["pass"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("ids")
    p.add_argument("--ids", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--long", action="store_true")
    p.add_argument("--repeat", action="store_true")
    lp = sub.add_parser("long-prompts")
    lp.add_argument("--ids", type=pathlib.Path, required=True)
    lp.add_argument("--out", type=pathlib.Path, required=True)
    lp.add_argument("--repeat", action="store_true")
    w = sub.add_parser("wrap")
    w.add_argument("--rows", type=pathlib.Path, required=True)
    w.add_argument("--ids", type=pathlib.Path, required=True)
    w.add_argument("--settings", type=pathlib.Path, required=True)
    w.add_argument("--engine", required=True)
    w.add_argument("--engine-pin", required=True)
    w.add_argument("--checkpoint", required=True)
    w.add_argument("--image")
    w.add_argument("--driver", nargs="+", default=[])
    w.add_argument("--out", type=pathlib.Path, required=True)
    k = sub.add_parser("walk")
    k.add_argument("--candidate", type=pathlib.Path, required=True)
    k.add_argument("--reference", type=pathlib.Path, required=True)
    k.add_argument("--bounds", type=pathlib.Path, required=True)
    k.add_argument("--report", type=pathlib.Path)
    d = sub.add_parser("depths")
    d.add_argument("--candidate", type=pathlib.Path, required=True)
    d.add_argument("--reference", type=pathlib.Path, required=True)
    q = sub.add_parser("quality")
    q.add_argument("--ids", type=pathlib.Path, required=True)
    q.add_argument("--governing", type=pathlib.Path, nargs=2, required=True, metavar=("ROWS", "WALK"))
    q.add_argument("--variance", nargs="*", default=[], help="ROWS WALK pairs: write bounds")
    q.add_argument("--floor-pct", type=float, default=2.0)
    q.add_argument("--floor-prefix", type=float, default=0.05)
    q.add_argument("--out", type=pathlib.Path)
    q.add_argument("--candidate", type=pathlib.Path, nargs=2, metavar=("ROWS", "WALK"))
    q.add_argument("--bounds", type=pathlib.Path)
    q.add_argument("--report", type=pathlib.Path)
    args = parser.parse_args()
    try:
        return {"ids": ids, "long-prompts": long_prompts, "wrap": wrap, "walk": walk, "depths": depths,
                "quality": quality}[args.mode](args)
    except lg.Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
