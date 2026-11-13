#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice J1b's matched A/B launcher (README.md): one llmp-runtime binary
served once per arm, prompts alone (LLMP_DIAGNOSTIC_PROMPTS_ALONE=1) or
joined (=0), in the order given, each time running COMMAND against it.

    arms.py --runtime BIN --store DIR --artifact ID --out DIR --arms alone,joined
            [--slots N] [--context N] [--chunk N] [--env K=V ...] -- COMMAND...

COMMAND runs with LLMP_BASE (the runtime's URL), LLMP_MODEL and LLMP_ARM_OUT
(OUT/<arm>) set. After each arm the runtime's `serving final` line (its
prompt steps, chunks, rows and joined steps) is written to
OUT/<arm>/final.json. The configuration is F1's (../m35-qwen38-27b/native.py)
with only slots, context and chunk set. --env adds a diagnostic switch to
every arm's runtime (slice J1c's follow-up: LLMP_DIAGNOSTIC_JOINED_PROMPT_ROWS).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(REPO / "tools"))
from speed_gate import Service  # noqa: E402

PORT = 18927
ARMS = {"alone": "1", "joined": "0"}


def config(args, out: pathlib.Path) -> pathlib.Path:
    text = ("schema_version = 2\n[storage]\n"
            f'data_dir = "{out / "data"}"\ninstalled = "{args.store}"\n'
            f'[client]\nbind = ["loopback"]\nport = {PORT}\n'
            f'[models.{args.alias}]\nartifact = "{args.artifact}"\ncontext = {args.context}\n'
            f'prefill_chunk = {args.chunk}\nmax_slots = {args.slots}\nkv_cache_encoding = "f16"\n')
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
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--alias", default="qwen27")
    parser.add_argument("--arms", required=True)
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--chunk", type=int, default=4096)
    parser.add_argument("--env", action="append", default=[])
    parser.add_argument("command", nargs="+")
    args = parser.parse_args()
    runtime = args.runtime.resolve()
    sha = hashlib.sha256(runtime.read_bytes()).hexdigest()
    print(f"runtime {runtime} sha256 {sha}", flush=True)
    status = 0
    for arm in args.arms.split(","):
        out = args.out / arm
        out.mkdir(parents=True, exist_ok=False)
        cfg = config(args, out)
        env = dict(e.split("=", 1) for e in args.env)
        env["LLMP_DIAGNOSTIC_PROMPTS_ALONE"] = ARMS[arm]
        (out / "launch.json").write_text(json.dumps(
            {"arm": arm, "runtime": str(runtime), "runtime_sha256": sha, "runtime_env": env,
             "artifact": args.artifact, "config": cfg.read_text()}, indent=2) + "\n")
        service = Service(runtime, cfg, out, PORT, env)
        try:
            ready = service.wait_ready(timeout=600)
            print(f"{arm}: ready in {ready:.1f} s", flush=True)
            child = dict(os.environ, LLMP_BASE=f"http://127.0.0.1:{PORT}", LLMP_MODEL=args.alias,
                         LLMP_ARM_OUT=str(out))
            status |= subprocess.call(args.command, env=child)
        finally:
            ended = service.stop()
        final = final_line(out / "runtime.log", args.alias)
        (out / "final.json").write_text(json.dumps({"ended": ended, "final": final}, indent=2)
                                        + "\n")
        counts = {k: final.get(k) for k in ("prefill_steps", "prefill_chunks", "prefill_rows",
                                            "joined_prefill_steps", "joined_prefill_rows")} \
            if final else None
        print(f"{arm}: {ended} {json.dumps(counts)}", flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
