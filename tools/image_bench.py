#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Concurrent image generation (slice IMGB): images/s and each request's latency.

A cell is C concurrent requests of n images each (`CxN`). Every request of a
pass is sent at once (a barrier), each its own prompt and seed; per cell,
from the client's monotonic clock:

  wall_s       first send to last response
  images_s     the cell's images / wall_s (whole-run throughput)
  latency_s    each request's send to its response (mean and max)
  pngs         each image's PNG SHA-256 (a repeat at the same composition
               must give the same bytes; compare with another arm's)

A cell's first pass installs its batch's geometry (its graphs compile and
plan); `--repeats` passes follow, and the summary reports the warm ones.

    image_bench.py run --runtime RT --models-toml FILE --model NAME --out FILE
                       [--runtime-env LLMP_DIAGNOSTIC_IMAGE_BATCH=1] [--cells 1x1,2x1,4x1,1x4]
                       [--size 1024x1024] [--steps 20] [--repeats 2] [--label L]
    image_bench.py summary FILE...
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import pathlib
import shutil
import statistics
import struct
import sys
import threading
import time
import zlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import speed_gate as sg  # noqa: E402

# Distinct prompts of different token counts (a batch pads its shorter
# members' text rows to its longest).
PROMPTS = [
    "A red teapot on a wooden table, soft morning light, studio photograph.",
    "A lighthouse on a rocky coast at dusk, waves breaking, oil painting.",
    "A small green robot reading a book in a library, watercolor illustration with warm tones.",
    "A bowl of ramen with a soft-boiled egg, top-down food photograph.",
    "A snowy mountain village at night, lanterns glowing, detailed digital art.",
    "A vintage bicycle leaning against a blue door in a narrow street.",
    "A fox in a field of sunflowers, golden hour, shallow depth of field.",
    "An astronaut planting a tree on the moon, cinematic lighting.",
]


def parse_cells(text: str) -> list[tuple[int, int]]:
    cells = []
    for part in text.split(","):
        c, n = part.strip().lower().split("x")
        cells.append((int(c), int(n)))
    return cells


def make_edit_fixture_b64(width: int = 256, height: int = 256) -> str:
    """Deterministic RGB PNG: centered red square on pale background (matches P7a)."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw = bytearray()
    x0, x1 = width // 4, (3 * width) // 4
    y0, y1 = height // 4, (3 * height) // 4
    for y in range(height):
        raw.append(0)
        for x in range(width):
            if x0 <= x < x1 and y0 <= y < y1:
                raw.extend((220, 30, 30))
            else:
                raw.extend((240, 240, 240))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def generate(port: int, path: str, body: dict, out: dict, start: threading.Barrier) -> None:
    payload = json.dumps(body)
    start.wait()
    sent = time.monotonic()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
        conn.request("POST", path, payload,
                     {"Content-Type": "application/json"})
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
    except OSError as e:
        out.update(sent=sent, done=time.monotonic(), status=0, error=str(e))
        return
    out.update(sent=sent, done=time.monotonic(), status=resp.status)
    if resp.status != 200:
        out["error"] = data[:400].decode("utf-8", "replace")
        return
    images = json.loads(data).get("data", [])
    out["pngs"] = [hashlib.sha256(base64.b64decode(i["b64_json"])).hexdigest() for i in images]


def run_pass(port: int, model: str, concurrency: int, n: int, size: str, steps: int,
             seed_base: int, edit_b64: str | None = None) -> dict:
    start = threading.Barrier(concurrency)
    outs: list[dict] = [{} for _ in range(concurrency)]
    threads = []
    path = "/v1/images/edits" if edit_b64 is not None else "/v1/images/generations"
    for k in range(concurrency):
        if edit_b64 is not None:
            body = {"model": model,
                    "prompt": "Change the red square to blue, preserve the pale background.",
                    "image": edit_b64, "n": n, "size": size,
                    "num_inference_steps": steps, "seed": seed_base + 1000 * k,
                    "response_format": "b64_json"}
        else:
            body = {"model": model, "prompt": PROMPTS[k % len(PROMPTS)], "n": n, "size": size,
                    "num_inference_steps": steps, "seed": seed_base + 1000 * k,
                    "response_format": "b64_json"}
        threads.append(threading.Thread(target=generate, args=(port, path, body, outs[k], start)))
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    first = min(o["sent"] for o in outs)
    last = max(o["done"] for o in outs)
    wall = last - first
    ok = all(o.get("status") == 200 for o in outs)
    latencies = [o["done"] - o["sent"] for o in outs]
    return {"concurrency": concurrency, "n": n, "ok": ok, "wall_s": wall,
            "images_s": concurrency * n / wall if ok else 0.0,
            "latency_mean_s": statistics.mean(latencies), "latency_max_s": max(latencies),
            "requests": [{k: v for k, v in o.items() if k not in ("sent", "done")}
                         | {"latency_s": o["done"] - o["sent"]} for o in outs]}


def cmd_run(args: argparse.Namespace) -> int:
    runtime = pathlib.Path(args.runtime).resolve()
    share = pathlib.Path(args.share).expanduser()
    out = pathlib.Path(args.out)
    run_dir = out.parent / (out.stem + "-work")
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, mode=0o700)
    env = sg.parse_runtime_env(args.runtime_env)
    sg.check_runtime_env(runtime, env)
    installed = str(pathlib.Path(args.installed).expanduser()) if args.installed else f"{{share}}/{sg.V1_STORE}"
    template = ('schema_version = 2\n[storage]\ndata_dir = "{data}"\n'
                f'installed = "{installed}"\n'
                '[client]\nbind = ["loopback"]\nport = {port}\n'
                + pathlib.Path(args.models_toml).read_text())
    config = run_dir / "node.toml"
    config.write_text(sg.render_config(template, share, run_dir / "data", args.port))
    edit_b64 = make_edit_fixture_b64() if args.edit else None
    record = {"label": args.label, "runtime": str(runtime), "runtime_sha256": sg.sha256_file(runtime),
              "runtime_env": env, "models_toml": pathlib.Path(args.models_toml).read_text(),
              "host": sg.host_facts(), "size": args.size, "steps": args.steps,
              "mode": "edit" if args.edit else "t2i", "cells": []}
    service = sg.Service(runtime, config, run_dir, args.port, env)
    sampler = sg.MemorySampler()
    try:
        record["ready_s"] = service.wait_ready()
        for concurrency, n in parse_cells(args.cells):
            passes = [run_pass(args.port, args.model, concurrency, n, args.size, args.steps,
                               args.seed, edit_b64) for _ in range(1 + args.repeats)]
            record["cells"].append({"cell": f"{concurrency}x{n}", "passes": passes})
            print(json.dumps({"cell": f"{concurrency}x{n}",
                              "images_s": [round(p["images_s"], 4) for p in passes],
                              "latency_mean_s": [round(p["latency_mean_s"], 2) for p in passes]}),
                  flush=True)
    finally:
        record["memory"] = sampler.stop()
        record["stop"] = service.stop()
    out.write_text(json.dumps(record, indent=1) + "\n")
    shutil.rmtree(run_dir, ignore_errors=True)
    return 0


def cmd_summary(args: argparse.Namespace) -> int:
    for path in args.files:
        record = json.loads(pathlib.Path(path).read_text())
        print(f"{record['label']} ({record['size']}, {record['steps']} steps,"
              f" peak {record['memory'].get('peak_gib', 0):.1f} GiB)")
        for cell in record["cells"]:
            warm = cell["passes"][1:] or cell["passes"]
            rates = [p["images_s"] for p in warm]
            lat = [p["latency_mean_s"] for p in warm]
            lmax = [p["latency_max_s"] for p in warm]
            ok = all(p["ok"] for p in cell["passes"])
            print(f"  {cell['cell']:>5}: images/s {min(rates):.4f}-{max(rates):.4f}"
                  f"  latency mean {min(lat):.2f}-{max(lat):.2f} s, max {max(lmax):.2f} s"
                  f"  cold pass {cell['passes'][0]['wall_s']:.1f} s{'' if ok else '  FAILED'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--runtime", required=True)
    run.add_argument("--share", default="~/.local/share/llmp")
    run.add_argument("--installed", default="")
    run.add_argument("--models-toml", required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--port", type=int, default=18093)
    run.add_argument("--runtime-env", action="append")
    run.add_argument("--cells", default="1x1,2x1,4x1,1x4")
    run.add_argument("--size", default="1024x1024")
    run.add_argument("--steps", type=int, default=20)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--repeats", type=int, default=2)
    run.add_argument("--edit", action="store_true")
    run.add_argument("--label", default="")
    run.set_defaults(func=cmd_run)
    summary = sub.add_parser("summary")
    summary.add_argument("files", nargs="+")
    summary.set_defaults(func=cmd_summary)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
