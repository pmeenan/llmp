#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice K1's matched A/B (README.md): one llmp-runtime binary, served once per
arm and prefill chunk, MMQ's stream-k tiles in upstream's order
(LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP=0) or the launcher's column groups (unset).

    arms.py --runtime BIN --store DIR --artifact ID --alias NAME --ids IDS.i32
            --out DIR --chunks 1024,2048,4096 --first upstream|grouped
            --length L [--cells C] [--repeats N] [--slots N] [--context N]
            [--env K=V ...] [--single]

For each chunk the two arms run in turn, the first arm alternating from
chunk to chunk (--first names the first chunk's). In each arm: one warm
wave, then N timed waves of C distinct L-ID prompts released together
(literal completions, max_tokens 1: the wave's wall is its last time to
first token). Prompts never repeat within a process (distinct start
offsets), so no prefix is reused. --env adds a variable to both arms
(LLMP_DIAGNOSTIC_PROMPTS_ALONE=0 for joined steps). --single runs the
--first arm alone (slice J1c's follow-up cap study, grouped only). Rows go to
OUT/summary.json and stdout, with each arm's `serving final` counters.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(HERE.parent / "m35-qwen38-27b"))
from bench import read_ids, together  # noqa: E402
from speed_gate import Service  # noqa: E402

PORT = 18931
ARMS = {"upstream": {"LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP": "0"}, "grouped": {}}
STEP = 997


def config(args, out: pathlib.Path, chunk: int) -> pathlib.Path:
    text = ("schema_version = 2\n[storage]\n"
            f'data_dir = "{out / "data"}"\ninstalled = "{args.store}"\n'
            f'[client]\nbind = ["loopback"]\nport = {PORT}\n'
            f'[models.{args.alias}]\nartifact = "{args.artifact}"\ncontext = {args.context}\n'
            f'prefill_chunk = {chunk}\nmax_slots = {args.slots}\nkv_cache_encoding = "f16"\n')
    path = out / "llmp.toml"
    path.write_text(text)
    return path


def final_line(log: pathlib.Path, alias: str) -> dict | None:
    prefix = f"serving final {alias}: "
    found = None
    for line in log.read_text(errors="replace").splitlines():
        at = line.find(prefix)
        if at >= 0:
            found = json.loads(line[at + len(prefix):])
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runtime", type=pathlib.Path, required=True)
    parser.add_argument("--store", type=pathlib.Path, required=True)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--alias", required=True)
    parser.add_argument("--ids", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--chunks", type=lambda s: [int(x) for x in s.split(",")], required=True)
    parser.add_argument("--first", choices=sorted(ARMS), required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--cells", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--env", action="append", default=[])
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args()
    runtime = args.runtime.resolve()
    sha = hashlib.sha256(runtime.read_bytes()).hexdigest()
    print(f"runtime {runtime} sha256 {sha}", flush=True)
    extra = dict(item.split("=", 1) for item in args.env)
    ids = read_ids(args.ids)
    span = len(ids) - args.length
    if span <= 0:
        raise SystemExit("not enough IDs for this length")
    order = [args.first, "grouped" if args.first == "upstream" else "upstream"]
    if args.single:
        order = [args.first]
    rows = []
    status = 0
    for index, chunk in enumerate(args.chunks):
        for arm in order if index % 2 == 0 else order[::-1]:
            out = args.out / f"c{chunk}-{arm}"
            out.mkdir(parents=True, exist_ok=False)
            cfg = config(args, out, chunk)
            env = dict(ARMS[arm], **extra)
            (out / "launch.json").write_text(json.dumps(
                {"arm": arm, "chunk": chunk, "runtime": str(runtime), "runtime_sha256": sha,
                 "runtime_env": env, "artifact": args.artifact, "config": cfg.read_text()},
                indent=2) + "\n")
            service = Service(runtime, cfg, out, PORT, env)
            used = 0
            walls = []
            try:
                ready = service.wait_ready(timeout=900)
                base = f"http://127.0.0.1:{PORT}"
                for run in range(args.repeats + 1):
                    prompts = []
                    for _ in range(args.cells):
                        start = (used * STEP) % span
                        used += 1
                        prompts.append(ids[start:start + args.length])
                    wall, results = together("llmp", base, args.alias, prompts, 1)
                    if run > 0:
                        walls.append(max(r["wall"] for r in results))
            except Exception as error:  # noqa: BLE001 (recorded, the queue continues)
                print(f"c{chunk} {arm}: failed: {error}", flush=True)
                status = 1
            finally:
                ended = service.stop()
            final = final_line(out / "runtime.log", args.alias)
            counts = {k: final.get(k) for k in ("prefill_steps", "prefill_chunks", "prefill_rows",
                                                "joined_prefill_steps", "joined_prefill_rows")} \
                if final else None
            row = {"chunk": chunk, "arm": arm, "ready_s": ready if walls else None,
                   "walls": walls, "ended": ended, "counts": counts,
                   "median_s": statistics.median(walls) if walls else None,
                   "tok_s": args.cells * args.length / statistics.median(walls) if walls
                   else None}
            print(json.dumps(row), flush=True)
            rows.append(row)
    (args.out / "summary.json").write_text(json.dumps(
        {"runtime_sha256": sha, "artifact": args.artifact, "length": args.length,
         "cells": args.cells, "repeats": args.repeats, "env": extra, "rows": rows},
        indent=1) + "\n")
    return status


if __name__ == "__main__":
    sys.exit(main())
