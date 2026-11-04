#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Speculative decoding of Qwen3.8-27B with its MTP drafter: greedy equality,
acceptance per depth and decode gain, llmpalooza against llama.cpp (README.md).

    spec.py prompts --base URL --ids IDS.i32 --agentic FILE --out PROMPTS.json
        The corpus prompts (eight windows of 1,024 of F1's IDs, bench.py's stride)
        and the agentic transcripts (docs/experiments/m35-dspark-confidence-budget/
        agentic_prompts.json) rendered by llama-server's /apply-template from the
        GGUF's own template and tokenized by its /tokenize: one set of IDs both
        engines run.
    spec.py run --api llmp|llama --base URL --prompts PROMPTS.json --out OUT.json
                [--model NAME] [--gen 128] [--cells 1,2,4] [--calibration FILE]
                [--metrics]
        For each cell C, every prompt once, C released together (groups in order):
        the group with 1 token (cold), then each request a GEN-token greedy completion
        with its top-2 log probabilities (tokens and margins); aggregate decode tok/s =
        sum(tokens - 1) / (wall_gen - wall_1), summed over the cell's groups, where
        wall_1 is the cold 1-token group's for llama.cpp (cache_prompt false) and, for
        llmpalooza (which continues the prompt's state), a third 1-token group's after
        GEN, starting from the same cached prompt as GEN did. Acceptance per depth: llmpalooza's from the runtime's
        LLMP_DIAGNOSTIC_DRAFT_CALIBRATION log (--calibration: the lines each cell
        added; `accepted` drafts of each judged verify), llama.cpp's from its
        /metrics counters (--metrics: accepted tokens per draft position over
        verification steps). Depth d's rate: the share of verifies whose first d
        drafts were all accepted.
    spec.py serve --runtime BIN --store DIR --artifact ID [--drafter ID] --prompts PROMPTS.json
                  --out DIR [--slots 4] [--context 16384] [--gen 128] [--cells 1,2,4]
        One llmp-runtime (loopback; production defaults but context, slots and F16 K/V, as
        F1's native.py), speculating with DRAFTER when given (its draft-calibration log in
        DIR/calibration), then `run --api llmp` against it into DIR/run.json.
    spec.py compare --plain OUT.json --spec OUT.json [--near-tie 0.5] [--report FILE]
        Each speculative request's tokens against the same prompt's plain C1
        tokens: equal, or parting first where the plain run's top-1 minus top-2
        margin is below the near tie (prereg.json); anything else fails.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import struct
import sys
import threading
import time
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
STRIDE = 1531


def post(base: str, path: str, body: dict) -> dict:
    request = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=3600) as response:
        return json.loads(response.read())


def get(base: str, path: str) -> str:
    with OPENER.open(base + path, timeout=60) as response:
        return response.read().decode()


def prompts(args) -> int:
    raw = args.ids.read_bytes()
    ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))
    out = [{"id": f"corpus-{i}", "set": "corpus", "ids": ids[i * STRIDE:i * STRIDE + 1024]}
           for i in range(8)]
    agentic = json.loads(args.agentic.read_text())
    for p in agentic["prompts"]:
        body = {"messages": p["messages"], "add_generation_prompt": True}
        if p.get("tools"):
            body["tools"] = p["tools"]
        text = post(args.base, "/apply-template", body)["prompt"]
        tokens = post(args.base, "/tokenize", {"content": text, "add_special": False,
                                               "parse_special": True})["tokens"]
        out.append({"id": p["id"], "set": "agentic", "ids": tokens})
    args.out.write_text(json.dumps({"format": "llmp-p2a-spec-prompts/1",
                                    "source": "F1 ids (stride 1531, 1,024 each) and "
                                              f"{agentic['id']} via llama-server",
                                    "prompts": out}) + "\n")
    for p in out:
        print(p["id"], len(p["ids"]))
    return 0


def complete(api: str, base: str, model: str, prompt: list[int], gen: int) -> dict:
    started = time.monotonic()
    if api == "llmp":
        reply = post(base, "/v1/completions",
                     {"model": model, "prompt": prompt, "max_tokens": gen, "temperature": 0,
                      "return_tokens_as_token_ids": True, "logprobs": 2})
        wall = time.monotonic() - started
        lp = reply["choices"][0]["logprobs"]
        tokens = [int(t.removeprefix("token_id:")) for t in lp["tokens"]]
        tops = lp["top_logprobs"]
        cached = reply["usage"].get("prompt_tokens_details", {}).get("cached_tokens")
    else:
        reply = post(base, "/completion",
                     {"prompt": prompt, "n_predict": gen, "temperature": 0, "top_k": 1,
                      "cache_prompt": False, "return_tokens": True, "n_probs": 2})
        wall = time.monotonic() - started
        tokens = reply.get("tokens")
        tops = [{t["id"]: t["logprob"] for t in step["top_logprobs"]}
                for step in reply.get("completion_probabilities", [])]
        cached = reply.get("tokens_cached")
    margins = []
    for top in tops:
        values = sorted(top.values(), reverse=True)
        margins.append(values[0] - values[1] if len(values) > 1 else float("inf"))
    return {"wall": wall, "tokens": tokens, "margins": margins, "cached": cached}


def together(api, base, model, group, gen):
    results = [None] * len(group)
    barrier = threading.Barrier(len(group))

    def one(i):
        barrier.wait()
        results[i] = complete(api, base, model, group[i], gen)

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(group))]
    started = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return time.monotonic() - started, results


def metrics(base: str) -> dict:
    out = {"steps": 0.0, "per_pos": {}}
    for line in get(base, "/metrics").splitlines():
        if line.startswith("llamacpp:spec_decode_num_drafts_total "):
            out["steps"] = float(line.split()[-1])
        elif line.startswith("llamacpp:spec_decode_num_accepted_tokens_per_pos_total{"):
            pos = int(line.split('position="')[1].split('"')[0])
            out["per_pos"][pos] = float(line.split()[-1])
    return out


def lines(path: pathlib.Path | None) -> int:
    if path is None or not path.exists():
        return 0
    return len(path.read_text().splitlines())


def run(args) -> int:
    body = json.loads(args.prompts.read_text())
    items = body["prompts"]
    cells = []
    for cell in args.cells:
        before_lines = lines(args.calibration)
        before_metrics = metrics(args.base) if args.metrics else None
        gen_wall = one_wall = 0.0
        tokens = 0
        requests = []
        for start in range(0, len(items), cell):
            group = items[start:start + cell]
            if len(group) < cell:  # wrap so every group holds C requests
                group = group + items[:cell - len(group)]
            ids = [g["ids"] for g in group]
            # The prefill: a cold 1-token request (llama.cpp's every request is cold,
            # cache_prompt false). llmpalooza continues a conversation's state, so its
            # GEN request reuses the prompt the first one prefilled; a second 1-token
            # request then pays the same cached start, and the decode is GEN's wall less
            # that one's (each request's cached_tokens is recorded).
            if args.single:  # one GEN group alone (a smoke: no prefill wall, no decode rate)
                wall, results = together(args.api, args.base, args.model, ids, args.gen)
                gen_wall += wall
                for g, r in zip(group, results):
                    tokens += len(r["tokens"]) - 1
                    requests.append({"id": g["id"], "set": g["set"], "group": start, **r})
                continue
            wall1, firsts = together(args.api, args.base, args.model, ids, 1)
            wall, results = together(args.api, args.base, args.model, ids, args.gen)
            if args.api == "llmp":
                wall1, seconds = together(args.api, args.base, args.model, ids, 1)
                for r, f, c in zip(results, firsts, seconds):
                    r["cached_first"], r["cached_after"] = f["cached"], c["cached"]
            one_wall += wall1
            gen_wall += wall
            for g, r in zip(group, results):
                tokens += len(r["tokens"]) - 1
                requests.append({"id": g["id"], "set": g["set"], "group": start, **r})
        row = {"cell": cell, "groups": (len(items) + cell - 1) // cell, "gen_wall_s": gen_wall,
               "prefill_wall_s": one_wall, "tokens": tokens,
               "decode_tok_s": None if args.single else tokens / (gen_wall - one_wall),
               "requests": requests}
        if args.calibration is not None:
            records = [json.loads(x) for x in
                       args.calibration.read_text().splitlines()[before_lines:]]
            row["calibration_lines"] = [before_lines, before_lines + len(records)]
            row["acceptance"] = acceptance_llmp(records)
        if args.metrics:
            after = metrics(args.base)
            steps = after["steps"] - before_metrics["steps"]
            row["acceptance"] = {
                "verifies": steps,
                "per_depth": [(after["per_pos"].get(i, 0) - before_metrics["per_pos"].get(i, 0))
                              / steps if steps else None for i in sorted(after["per_pos"])]}
        print(json.dumps({k: v for k, v in row.items() if k != "requests"}), flush=True)
        cells.append(row)
    args.out.write_text(json.dumps({"api": args.api, "gen": args.gen, "prompts_file": str(args.prompts),
                                    "cells": cells}, indent=1) + "\n")
    return 0


def acceptance_llmp(records: list[dict]) -> dict:
    """Depth d's rate: the share of verifies judging d or more drafts whose first d were kept."""
    depth = max((r["judged"] for r in records), default=0)
    per_depth = []
    for d in range(1, depth + 1):
        reached = [r for r in records if r["judged"] >= d]
        per_depth.append(sum(1 for r in reached if r["accepted"] >= d) / len(reached)
                         if reached else None)
    # llama.cpp's reading (its /metrics): accepted at position d over every verify.
    per_depth_all = [sum(1 for r in records if r["accepted"] >= d) / len(records)
                     if records else None for d in range(1, depth + 1)]
    return {"verifies": len(records), "judged": sum(r["judged"] for r in records),
            "accepted": sum(r["accepted"] for r in records), "per_depth": per_depth,
            "per_depth_all": per_depth_all,
            # The verifies that judged the full depth alone (llama.cpp always does).
            "per_depth_full": [sum(1 for r in records if r["judged"] == depth and r["accepted"] >= d)
                               / max(1, sum(1 for r in records if r["judged"] == depth))
                               for d in range(1, depth + 1)],
            "judged_histogram": {str(d): sum(1 for r in records if r["judged"] == d)
                                 for d in range(1, depth + 1)}}


def serve(args) -> int:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "tools"))
    from speed_gate import Service  # noqa: E402
    import hashlib
    port = 18937
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    model = ("[models.qwen27]\n"
             f'artifact = "{args.artifact}"\ncontext = {args.context}\nmax_slots = {args.slots}\n'
             'kv_cache_encoding = "f16"\n')
    env = {}
    if args.drafter:
        model += f'drafter = "{args.drafter}"\nspeculation = true\n'
        for line in args.setting:  # extra model settings, "key = value"
            model += line + "\n"
        (out / "calibration").mkdir()
        env["LLMP_DIAGNOSTIC_DRAFT_CALIBRATION"] = str(out / "calibration")
    cfg = out / "llmp.toml"
    cfg.write_text("schema_version = 2\n[storage]\n"
                   f'data_dir = "{out / "data"}"\ninstalled = "{args.store}"\n'
                   f'[client]\nbind = ["loopback"]\nport = {port}\n' + model)
    (out / "launch.json").write_text(json.dumps({
        "runtime": str(args.runtime),
        "runtime_sha256": hashlib.sha256(args.runtime.read_bytes()).hexdigest(),
        "config": cfg.read_text(), "env": env}, indent=1) + "\n")
    service = Service(args.runtime, cfg, out, port, env)
    print(f"ready in {service.wait_ready(timeout=900):.1f} s", flush=True)
    try:
        args.api, args.base, args.model, args.metrics = "llmp", f"http://127.0.0.1:{port}", "qwen27", False
        args.calibration = (out / "calibration" / "qwen27.draft-calibration.jsonl"
                            if args.drafter else None)
        args.out = out / "run.json"
        status = run(args)
    finally:
        print(service.stop(), flush=True)
    return status


def compare(args) -> int:
    plain = json.loads(args.plain.read_text())
    spec = json.loads(args.spec.read_text())
    solo = {r["id"]: r for r in next(c for c in plain["cells"] if c["cell"] == 1)["requests"]}
    report, ok = [], True
    for cell in spec["cells"]:
        for r in cell["requests"]:
            ref = solo[r["id"]]
            mine, theirs = r["tokens"], ref["tokens"]
            part = next((k for k in range(min(len(mine), len(theirs))) if mine[k] != theirs[k]),
                        None)
            if part is None and len(mine) != len(theirs):
                part = min(len(mine), len(theirs))
            margin = ref["margins"][part] if part is not None and part < len(ref["margins"]) \
                else None
            near = part is not None and margin is not None and margin < args.near_tie
            good = part is None or near
            ok = ok and good
            report.append({"cell": cell["cell"], "id": r["id"], "equal": part is None,
                           "parts_at": part, "plain_margin": margin, "near_tie": near,
                           "pass": good})
    summary = {"pass": ok, "requests": len(report),
               "equal": sum(1 for x in report if x["equal"]),
               "near_ties": sum(1 for x in report if x["near_tie"]),
               "failures": [x for x in report if not x["pass"]], "near_tie": args.near_tie}
    print(json.dumps(summary, indent=1))
    if args.report:
        args.report.write_text(json.dumps({"summary": summary, "requests": report}, indent=1) + "\n")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--base", required=True)
    p.add_argument("--ids", type=pathlib.Path, required=True)
    p.add_argument("--agentic", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--api", choices=["llmp", "llama"], required=True)
    r.add_argument("--base", required=True)
    r.add_argument("--model", default="qwen27")
    r.add_argument("--prompts", type=pathlib.Path, required=True)
    r.add_argument("--out", type=pathlib.Path, required=True)
    r.add_argument("--gen", type=int, default=128)
    r.add_argument("--cells", type=lambda s: [int(x) for x in s.split(",")], default=[1, 2, 4])
    r.add_argument("--calibration", type=pathlib.Path)
    r.add_argument("--metrics", action="store_true")
    r.add_argument("--single", action="store_true")
    v = sub.add_parser("serve")
    v.add_argument("--runtime", type=pathlib.Path, required=True)
    v.add_argument("--store", type=pathlib.Path, required=True)
    v.add_argument("--artifact", required=True)
    v.add_argument("--drafter")
    v.add_argument("--prompts", type=pathlib.Path, required=True)
    v.add_argument("--out", type=pathlib.Path, required=True)
    v.add_argument("--slots", type=int, default=4)
    v.add_argument("--setting", action="append", default=[],
                   help="an extra model setting line for the speculative arm (key = value)")
    v.add_argument("--context", type=int, default=16384)
    v.add_argument("--gen", type=int, default=128)
    v.add_argument("--cells", type=lambda s: [int(x) for x in s.split(",")], default=[1, 2, 4])
    v.add_argument("--single", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("--plain", type=pathlib.Path, required=True)
    c.add_argument("--spec", type=pathlib.Path, required=True)
    c.add_argument("--near-tie", type=float, default=0.5)
    c.add_argument("--report", type=pathlib.Path)
    args = parser.parse_args()
    return {"prompts": prompts, "run": run, "serve": serve, "compare": compare}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
