#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice J3's matched A/B launcher (README.md, prereg-j3.json): two
llmp-runtime binaries (main's refbuild and this slice's), each served once
per arm in the order given, running COMMAND against it. J2's arms.py with a
runtime per arm and the context and slots as arguments:

    arms.py --main BIN --j3 BIN --store DIR --artifact ID --alias NAME
            --context N --slots N --out DIR --arms main,j3,... -- COMMAND...

Arms: `main` or `j3` (a `-k` suffix names a repeat). No prefill_chunk is
set: each arm serves its rule's own. COMMAND runs with LLMP_BASE, LLMP_MODEL
and LLMP_ARM_OUT (OUT/<arm>) set; the runtime's `serving final` line goes to
OUT/<arm>/final.json. --history-rows 0 serves plain decode (the diagnostic).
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

PORT = 18931


def config(args, out: pathlib.Path) -> pathlib.Path:
    text = ("schema_version = 2\n[storage]\n"
            f'data_dir = "{out / "data"}"\ninstalled = "{args.store}"\n'
            f'[client]\nbind = ["loopback"]\nport = {PORT}\n'
            f'[models.{args.alias}]\nartifact = "{args.artifact}"\ncontext = {args.context}\n'
            f"max_slots = {args.slots}\n"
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
    parser.add_argument("--main", type=pathlib.Path, required=True)
    parser.add_argument("--j3", type=pathlib.Path, required=True)
    parser.add_argument("--store", type=pathlib.Path, required=True)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--alias", required=True)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--slots", type=int, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--arms", required=True)
    parser.add_argument("--history-rows", type=int, default=None)
    parser.add_argument("--startup-only", action="store_true",
                        help="start and stop each arm (the admission check), no COMMAND")
    parser.add_argument("command", nargs="*")
    args = parser.parse_args()
    runtimes = {}
    for name in ("main", "j3"):
        path = getattr(args, name).resolve()
        runtimes[name] = (path, hashlib.sha256(path.read_bytes()).hexdigest())
        print(f"{name} runtime {path} sha256 {runtimes[name][1]}", flush=True)
    status = 0
    for arm in args.arms.split(","):
        runtime, sha = runtimes[arm.split("-")[0]]
        out = args.out / arm
        out.mkdir(parents=True, exist_ok=False)
        cfg = config(args, out)
        (out / "launch.json").write_text(json.dumps(
            {"arm": arm, "runtime": str(runtime), "runtime_sha256": sha,
             "artifact": args.artifact, "config": cfg.read_text()}, indent=2) + "\n")
        service = Service(runtime, cfg, out, PORT, {})
        try:
            try:
                ready = service.wait_ready(timeout=900)
            except Exception as error:  # noqa: BLE001 - recorded, the queue continues
                print(f"{arm}: did not start: {error}", flush=True)
                status |= 1
                continue
            print(f"{arm}: ready in {ready:.1f} s", flush=True)
            if not args.startup_only:
                child = dict(os.environ, LLMP_BASE=f"http://127.0.0.1:{PORT}",
                             LLMP_MODEL=args.alias, LLMP_ARM_OUT=str(out))
                status |= subprocess.call(args.command, env=child)
        finally:
            ended = service.stop()
        final = final_line(out / "runtime.log", args.alias)
        (out / "final.json").write_text(json.dumps({"ended": ended, "final": final}, indent=2)
                                        + "\n")
        counts = {k: final.get(k) for k in ("prefill_steps", "joined_prefill_steps",
                                            "joined_waves", "joined_units")} if final else None
        print(f"{arm}: {ended} {json.dumps(counts)}", flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
