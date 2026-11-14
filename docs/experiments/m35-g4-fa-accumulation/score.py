#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice G4's long-context teacher-forced scores (README.md), on a Spark.

    score.py score --runtime BIN --store DIR --artifact ID --alias NAME --context N
                   --chunk N --out DIR (--ids IDS.i32 --count N | --text FILE --chars N
                   [--repeat K] [--prefix TEXT] [--gemma4-turn])
    score.py compare --bands 0,8192,32768,65536,131072,262144 A/scores.jsonl B/scores.jsonl
    score.py gate --bounds BOUNDS.json --truth-pair T1 T2 --candidate C --truth T

`score` starts one fresh llmp-runtime (one slot, F16 KV, the given prefill
chunk, loopback), posts the whole prompt as one literal completion with
`max_tokens` 0 and `prompt_logprobs` 1, and writes scores.jsonl: per
position its target, NLL and the runtime's most likely token. A prompt is
either exact IDs (the first COUNT of an .i32 file) or text (the first CHARS
characters of FILE, repeated K times, after an unscored PREFIX).

`compare` reports, per band of positions, mean |dNLL|, the PPL change of
the second against the first and top-1 disagreements. `gate` applies
prereg.json's rule: the candidate against the truth, per band, within the
truth's own spread (truth-pair) as the bounds file states.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import struct
import sys
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(REPO / "tools"))
from k1_quality import GEMMA4_TURN  # noqa: E402
from speed_gate import Service  # noqa: E402

PORT = 18931
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(path: str, body: dict, timeout: float = 7200) -> dict:
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=timeout) as response:
        return json.loads(response.read())


def score(args) -> int:
    out: pathlib.Path = args.out
    out.mkdir(parents=True, exist_ok=False)
    if args.ids:
        raw = args.ids.read_bytes()
        ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))[: args.count]
        if len(ids) != args.count:
            raise SystemExit(f"{args.ids} holds fewer than {args.count} IDs")
        prompt: object = ids
        source = {"ids": str(args.ids), "ids_sha256": hashlib.sha256(raw).hexdigest(),
                  "count": args.count}
    else:
        text = args.text.read_text(encoding="utf-8")[: args.chars] * args.repeat
        prompt = args.prefix + text
        source = {"text": str(args.text), "chars": args.chars, "repeat": args.repeat,
                  "prefix": args.prefix,
                  "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}
    cfg = out / "llmp.toml"
    cfg.write_text("schema_version = 2\n[storage]\n"
                   f'data_dir = "{out / "data"}"\ninstalled = "{args.store}"\n'
                   f'[client]\nbind = ["loopback"]\nport = {PORT}\n'
                   f'[models.{args.alias}]\nartifact = "{args.artifact}"\n'
                   f"context = {args.context}\nprefill_chunk = {args.chunk}\n"
                   'max_slots = 1\nkv_cache_encoding = "f16"\n'
                   + args.extra_toml.replace("\\n", "\n") + ("\n" if args.extra_toml else ""))
    receipt = {"runtime": str(args.runtime),
               "runtime_sha256": hashlib.sha256(args.runtime.read_bytes()).hexdigest(),
               "artifact": args.artifact, "config": cfg.read_text(), "source": source}
    (out / "launch.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)
    service = Service(args.runtime, cfg, out, PORT, {})
    try:
        print(f"ready in {service.wait_ready(timeout=900):.1f} s", flush=True)
        started = time.monotonic()
        body = post("/v1/completions", {"model": args.alias, "prompt": prompt, "max_tokens": 0,
                                         "prompt_logprobs": 1})
        seconds = time.monotonic() - started
    finally:
        ended = service.stop()
    rows = body["choices"][0]["prompt_logprobs"]
    # The prefix's rows (a chat-format wrapper) are not scored when their count is given.
    prefix_rows = args.prefix_tokens if not args.ids else 0
    scored = 0
    with open(out / "scores.jsonl", "w") as lines:
        for position, entries in enumerate(rows):
            if entries is None or position < max(1, prefix_rows):
                continue
            # A row keeps the top 1 and the target (api_output.cc): one entry when the
            # target is the most likely token, else the rank-1 entry and the target's.
            best = next(int(k) for k, v in entries.items() if int(v["rank"]) == 1)
            others = [int(k) for k, v in entries.items() if int(v["rank"]) != 1]
            if len(entries) > 2 or len(others) > 1:
                raise SystemExit(f"position {position}: unexpected row {entries}")
            target = others[0] if others else best
            if args.ids and target != ids[position]:
                raise SystemExit(f"position {position}: the row scores {target}, not {ids[position]}")
            nll = -float(entries[str(target)]["logprob"])
            lines.write(json.dumps({"position": position, "target": target, "nll": nll,
                                    "argmax": best}, separators=(",", ":")) + "\n")
            scored += 1
    result = {"seconds": seconds, "usage": body.get("usage", {}), "scored": scored,
              "ended": ended}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    return 0


def load(path: pathlib.Path) -> dict[int, dict]:
    rows = {}
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            rows[row["position"]] = row
    return rows


def bands_of(text: str) -> list[tuple[int, int]]:
    edges = [int(x) for x in text.split(",")]
    return list(zip(edges, edges[1:]))


def compare_rows(a: dict[int, dict], b: dict[int, dict], lo: int, hi: int) -> dict | None:
    keys = [p for p in a if lo <= p < hi]
    if not keys:
        return None
    diff = nll_a = nll_b = 0.0
    top1 = 0
    nonfinite = 0
    for p in keys:
        ra, rb = a[p], b.get(p)
        if rb is None or ra["target"] != rb["target"]:
            raise SystemExit(f"position {p}: the dumps score different targets")
        if not (math.isfinite(ra["nll"]) and math.isfinite(rb["nll"])):
            nonfinite += 1
            continue
        diff += abs(ra["nll"] - rb["nll"])
        nll_a += ra["nll"]
        nll_b += rb["nll"]
        top1 += ra["argmax"] != rb["argmax"]
    n = len(keys) - nonfinite
    return {"band": [lo, hi], "positions": len(keys), "nonfinite": nonfinite,
            "mean_abs_nll_diff": diff / n, "ppl_a": math.exp(nll_a / n),
            "ppl_b": math.exp(nll_b / n),
            "ppl_delta_pct": 100.0 * (math.exp((nll_b - nll_a) / n) - 1.0),
            "top1_mismatches": top1}


def compare(args) -> int:
    a, b = load(args.a), load(args.b)
    report = [r for lo, hi in bands_of(args.bands) if (r := compare_rows(a, b, lo, hi))]
    for r in report:
        print(json.dumps(r))
    return 0


def gate(args) -> int:
    bounds = json.loads(args.bounds.read_text())
    rule = bounds["rule"]
    t1, t2 = load(args.truth_pair[0]), load(args.truth_pair[1])
    cand, truth = load(args.candidate), load(args.truth)
    status = 0
    for lo, hi in bands_of(bounds["bands"]):
        spread = compare_rows(t1, t2, lo, hi)
        got = compare_rows(truth, cand, lo, hi)
        if spread is None or got is None:
            continue
        mean_bound = rule["mean_factor"] * spread["mean_abs_nll_diff"]
        ppl_bound = max(rule["ppl_floor_pct"], rule["ppl_factor"] * abs(spread["ppl_delta_pct"]))
        top1_bound = max(1, rule["top1_factor"] * spread["top1_mismatches"])
        ok = (got["nonfinite"] == 0 and got["mean_abs_nll_diff"] <= mean_bound
              and abs(got["ppl_delta_pct"]) <= ppl_bound and got["top1_mismatches"] <= top1_bound)
        status |= 0 if ok else 1
        print(json.dumps({"band": [lo, hi], "pass": ok, "candidate": got,
                          "bounds": {"mean_abs_nll_diff": mean_bound, "ppl_delta_pct": ppl_bound,
                                     "top1_mismatches": top1_bound},
                          "truth_spread": spread}))
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("score")
    p.add_argument("--runtime", type=pathlib.Path, required=True)
    p.add_argument("--store", type=pathlib.Path, required=True)
    p.add_argument("--artifact", required=True)
    p.add_argument("--alias", required=True)
    p.add_argument("--context", type=int, required=True)
    p.add_argument("--chunk", type=int, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--ids", type=pathlib.Path)
    p.add_argument("--count", type=int)
    p.add_argument("--text", type=pathlib.Path)
    p.add_argument("--chars", type=int)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--prefix", default="")
    p.add_argument("--extra-toml", default="",
                   help="more lines for the model's table (a literal \\n separates them)")
    p.add_argument("--gemma4-turn", action="store_true",
                   help="prefix the text with Gemma 4's model turn (k1_quality.GEMMA4_TURN)")
    p.add_argument("--prefix-tokens", type=int, default=0,
                   help="rows of the prefix, not scored (text prompts)")
    c = sub.add_parser("compare")
    c.add_argument("--bands", default="0,8192,32768,65536,131072,262144")
    c.add_argument("a", type=pathlib.Path)
    c.add_argument("b", type=pathlib.Path)
    g = sub.add_parser("gate")
    g.add_argument("--bounds", type=pathlib.Path, required=True)
    g.add_argument("--truth-pair", type=pathlib.Path, nargs=2, required=True)
    g.add_argument("--candidate", type=pathlib.Path, required=True)
    g.add_argument("--truth", type=pathlib.Path, required=True)
    args = parser.parse_args()
    if args.mode == "score":
        args.runtime = args.runtime.resolve()
        args.out = args.out.resolve()  # the runtime refuses a relative data_dir
        if bool(args.ids) == bool(args.text):
            raise SystemExit("one of --ids or --text")
        if args.gemma4_turn:
            args.prefix = GEMMA4_TURN + args.prefix
        return score(args)
    return compare(args) if args.mode == "compare" else gate(args)


if __name__ == "__main__":
    sys.exit(main())
