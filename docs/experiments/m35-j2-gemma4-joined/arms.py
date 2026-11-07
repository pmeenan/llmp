#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice J2's matched A/B launcher (README.md, prereg-j2.json): one
llmp-runtime binary served once per arm, in the order given, each time
running COMMAND against it. J1b's arms.py with Gemma 4's configuration and
cap arms:

    arms.py --runtime BIN --store DIR --artifact ID --alias NAME --out DIR
            --arms alone,joined,r2048,... -- COMMAND...

Arms: `alone` (LLMP_DIAGNOSTIC_PROMPTS_ALONE=1), `joined` (the admitted
rule, no diagnostic), `r<N>` (joined, LLMP_DIAGNOSTIC_JOINED_PROMPT_ROWS=N;
r0 unbounded; a `-k` suffix names a repeat). The configuration is tools/speed_gate.py's Gemma row:
context 8,192, max_slots 4, the profile's prefill chunk. COMMAND runs with
LLMP_BASE, LLMP_MODEL and LLMP_ARM_OUT (OUT/<arm>) set; the runtime's
`serving final` line goes to OUT/<arm>/final.json. --history-rows 0
serves plain decode (the chat diagnostic, README).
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

PORT = 18929


def arm_env(name: str) -> dict:
    arm = name.split("-")[0]  # r2048-2: the candidate's second run
    if arm == "alone":
        return {"LLMP_DIAGNOSTIC_PROMPTS_ALONE": "1"}
    if arm == "joined":
        return {}
    if arm.startswith("r") and arm[1:].isdigit():
        return {"LLMP_DIAGNOSTIC_JOINED_PROMPT_ROWS": arm[1:]}
    raise SystemExit(f"unknown arm {arm}")


def config(args, out: pathlib.Path) -> pathlib.Path:
    text = ("schema_version = 2\n[storage]\n"
            f'data_dir = "{out / "data"}"\ninstalled = "{args.store}"\n'
            f'[client]\nbind = ["loopback"]\nport = {PORT}\n'
            f'[models.{args.alias}]\nartifact = "{args.artifact}"\ncontext = 8192\n'
            f"prefill_chunk = {args.chunk}\nmax_slots = 4\n"
            + (f"history_rows = {args.history_rows}\n" if args.history_rows is not None else ""))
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
    parser.add_argument("--chunk", type=int, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--arms", required=True)
    parser.add_argument("--history-rows", type=int, default=None,
                        help="history-copy speculation rows (0: plain decode; default the recipe's)")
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
        env = arm_env(arm)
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
