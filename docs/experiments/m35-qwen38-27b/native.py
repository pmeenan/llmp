#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""The native side of the Qwen3.8-27B Q-gate (README.md), on a Spark.

    native.py score --runtime BIN --store DIR --artifact ID --ids IDS.i32 --first N --out DIR
    native.py serve --runtime BIN --store DIR --artifact ID --out DIR [--slots N] [--context N]
                    -- COMMAND...   (runs COMMAND with LLMP_BASE set while the runtime serves)

`score` starts one fresh `llmp-runtime` (one slot, F16 KV, prefill chunk 512,
loopback), posts the exact IDs as a literal completion with `max_tokens` 0 and
`prompt_logprobs` 20, and writes scores.jsonl in collect_reference's format:
one line a scored position with the target's NLL (the runtime's double
log-sum-exp over the full row) and the 20 highest log probabilities.

F1_RUNTIME_ENV (NAME=VALUE pairs, comma separated) sets the runtime's own
diagnostic switches, which speed_gate's Service otherwise strips (slice K1's
matched A/B, ../m35-k1-mmq-width/).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import struct
import subprocess
import sys
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(REPO / "tools"))
from speed_gate import Service  # noqa: E402

# F1_PORT: another loopback port when a job on the host holds this one (KVQ4-2).
PORT = int(os.environ.get("F1_PORT", "18927"))
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
TOPK = 20


def config(args, out: pathlib.Path, slots: int, context: int, chunk: int) -> pathlib.Path:
    text = ("schema_version = 2\n[storage]\n"
            f'data_dir = "{out / "data"}"\ninstalled = "{args.store}"\n'
            f'[client]\nbind = ["loopback"]\nport = {PORT}\n'
            f'[models.{args.alias}]\nartifact = "{args.artifact}"\ncontext = {context}\n'
            # chunk 0: the model's own default (a recipe's qualified chunk, F3), not a setting
            + (f"prefill_chunk = {chunk}\n" if chunk else "")
            # F1_KV_ENCODING: another K/V encoding (KVQ4's "q4_0"); empty omits the key.
            + f'max_slots = {slots}\n'
            + (f'kv_cache_encoding = "{os.environ.get("F1_KV_ENCODING", "f16")}"\n'
               if os.environ.get("F1_KV_ENCODING", "f16") else "")
            # F1_RECURRENT_ENCODING: the recurrent state's encoding (Q35-C8's "f16" or "f32");
            # unset omits the key (the component's default).
            + (f'recurrent_state_encoding = "{os.environ["F1_RECURRENT_ENCODING"]}"\n'
               if os.environ.get("F1_RECURRENT_ENCODING") else "")
            # Extra tables (a diagnostic run's `[memory] mode`), recorded in launch.json.
            + os.environ.get("F1_EXTRA_TOML", "").replace("\\n", "\n"))
    path = out / "llmp.toml"
    path.write_text(text)
    return path


def post(path: str, body: dict, timeout: float = 3600) -> dict:
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=timeout) as response:
        return json.loads(response.read())


def read_ids(path: pathlib.Path) -> list[int]:
    raw = path.read_bytes()
    return list(struct.unpack(f"<{len(raw) // 4}i", raw))


def start(args, out: pathlib.Path, slots: int, context: int, chunk: int) -> Service:
    out.mkdir(parents=True, exist_ok=False)
    cfg = config(args, out, slots, context, chunk)
    receipt = {"runtime": str(args.runtime),
               "runtime_sha256": hashlib.sha256(args.runtime.read_bytes()).hexdigest(),
               "artifact": args.artifact, "config": cfg.read_text()}
    runtime_env = dict(item.split("=", 1)
                       for item in os.environ.get("F1_RUNTIME_ENV", "").split(",") if item)
    if runtime_env:
        receipt["runtime_env"] = runtime_env
    (out / "launch.json").write_text(json.dumps(receipt, indent=2) + "\n")
    service = Service(args.runtime, cfg, out, PORT, runtime_env)
    ready = service.wait_ready(timeout=600)
    print(f"ready in {ready:.1f} s", flush=True)
    return service


def score(args) -> int:
    ids = read_ids(args.ids)
    out = args.out
    service = start(args, out, 1, len(ids) + 1024, 512)
    try:
        started = time.monotonic()
        body = post("/v1/completions", {"model": args.alias, "prompt": ids, "max_tokens": 0,
                                         "prompt_logprobs": TOPK})
        seconds = time.monotonic() - started
    finally:
        ended = service.stop()
    rows = body["choices"][0]["prompt_logprobs"]
    if len(rows) != len(ids) or rows[0] is not None:
        raise SystemExit("prompt_logprobs geometry differs from the supplied IDs")
    with open(out / "scores.jsonl", "w") as lines:
        for position in range(args.first, len(ids)):
            entries = rows[position]
            target = ids[position]
            nll = -float(entries[str(target)]["logprob"])
            ranked = sorted(((int(k), float(v["logprob"]), int(v["rank"]))
                             for k, v in entries.items()), key=lambda e: e[2])
            top = [[k, lp] for k, lp, rank in ranked if rank <= TOPK][:TOPK]
            lines.write(json.dumps({"document": 0, "position": position, "target": target,
                                    "nll": nll, "top": top}, separators=(",", ":")) + "\n")
    usage = body.get("usage", {})
    (out / "result.json").write_text(json.dumps({"seconds": seconds, "usage": usage,
                                                 "ended": ended}, indent=2) + "\n")
    print(f"scored {len(ids) - args.first} positions in {seconds:.1f} s; {ended}")
    return 0


def serve(args) -> int:
    service = start(args, args.out, args.slots, args.context, args.chunk)
    try:
        env = dict(os.environ, LLMP_BASE=f"http://127.0.0.1:{PORT}", LLMP_MODEL=args.alias)
        status = subprocess.call(args.command, env=env)
    finally:
        print(service.stop())
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("score", "serve"):
        p = sub.add_parser(name)
        p.add_argument("--runtime", type=pathlib.Path, required=True)
        p.add_argument("--store", type=pathlib.Path, required=True)
        p.add_argument("--artifact", required=True)
        p.add_argument("--out", type=pathlib.Path, required=True)
        # The model's name in the configuration (another family's own).
        p.add_argument("--alias", default="qwen27")
        if name == "score":
            p.add_argument("--ids", type=pathlib.Path, required=True)
            p.add_argument("--first", type=int, required=True)
        else:
            p.add_argument("--slots", type=int, default=1)
            p.add_argument("--context", type=int, default=40960)
            p.add_argument("--chunk", type=int, default=0, help="prefill rows per chunk; 0 = the model's own policy chunk")
            p.add_argument("command", nargs="+")
    args = parser.parse_args()
    args.runtime = args.runtime.resolve()
    return score(args) if args.mode == "score" else serve(args)


if __name__ == "__main__":
    sys.exit(main())
