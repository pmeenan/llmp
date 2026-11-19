#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Staggered arrivals during decode (XM9): whole-run wall, first tokens and decode stalls.

A cell is a width W and a prompt size. Request 0 is sent at once; request k is
sent `--gap` seconds after request k-1 streamed its first token, so every later
prompt arrives while the earlier requests decode. Per cell, from the client's
monotonic clock:

  wall_s        first send to last [DONE]
  tok_s         completion tokens of every request / wall_s (whole-run throughput)
  ttft_s        each request's send to its first streamed token (mean and max)
  stall_s       per decoding stream, the longest gap between its streamed chunks
                after its first token (max over streams), and
  stalled_s     the sum over streams of gaps longer than 4x that stream's median gap
  tail_s        last send to last [DONE]; ttft_arrivals_mean_s, the later requests' TTFT

With --gap the arrivals depend on the arm (a later first token delays the next send),
so compare arms with --interval (open loop, the same send times) for tok_s.

    arrival_bench.py run --runtime RT --models-toml FILE --model NAME --out FILE
                         [--runtime-env LLMP_DIAGNOSTIC_X=V ...] [--cells 2x30000,4x3700]
                         [--gap S] [--max-tokens N] [--repeats R] [--label L]
    arrival_bench.py attach --port P --model NAME --out FILE [...]   (a running server)
    arrival_bench.py summary FILE...

Prompts are speed_gate.py's corpus passages, distinct within a run. Greedy, streamed.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys
import threading
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import speed_gate as sg  # noqa: E402


def parse_cells(text: str) -> list[tuple[int, int]]:
    cells = []
    for part in text.split(","):
        width, _, chars = part.partition("x")
        cells.append((int(width), int(chars)))
    return cells


def run_cell(port: int, model: str, corpus: str, first: int, width: int, chars: int,
             max_tokens: int, gap: float, interval: float = 0.0) -> dict:
    results: list = [None] * width
    firsts = [threading.Event() for _ in range(width)]
    threads = []

    def one(i: int) -> None:
        body = {"model": model, "stream": True, "stream_options": {"include_usage": True},
                "temperature": 0, "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": sg.prompt(corpus, first + i, chars)}]}
        record: dict = {}
        results[i] = record
        record.update(stream_with_first(port, body, firsts[i]))
        firsts[i].set()  # an error also releases the next arrival

    t0 = time.monotonic()
    for i in range(width):
        if i and interval > 0:  # open loop: the same send times in every arm
            time.sleep(max(0.0, t0 + i * interval - time.monotonic()))
        elif i:
            firsts[i - 1].wait(timeout=3600)
            time.sleep(gap)
        t = threading.Thread(target=one, args=(i,))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    return summarize(results, width, chars, first)


def stream_with_first(port: int, body: dict, first: threading.Event) -> dict:
    """speed_gate.stream_chat, signalling the first streamed token as it lands."""
    import http.client
    record: dict = {"error": None}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
    try:
        conn.connect()
        record["t_send"] = time.monotonic()
        conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            record["error"] = f"HTTP {response.status}: {response.read()[:300]!r}"
            return record
        times: list[float] = []
        for raw in response:
            line = raw.strip()
            if not line.startswith(b"data: "):
                continue
            data = line[6:]
            now = time.monotonic()
            if data == b"[DONE]":
                record["t_end"] = now
                break
            event = json.loads(data)
            if "error" in event:
                record["error"] = "SSE error: " + json.dumps(event["error"])[:300]
                return record
            if event.get("usage"):
                record["usage"] = event["usage"]
            for choice in event.get("choices", []):
                delta = choice.get("delta") or {}
                if (delta.get("reasoning") or "") + (delta.get("content") or ""):
                    times.append(now)
                    if "t_first" not in record:
                        record["t_first"] = now
                        first.set()
        record["times"] = times
    except Exception as e:  # recorded with the cell
        record["error"] = f"{type(e).__name__}: {e}"
    finally:
        conn.close()
    return record


def summarize(results: list[dict], width: int, chars: int, first: int) -> dict:
    cell = {"width": width, "prompt_chars": chars, "first_prompt": first, "problems": []}
    if any(r.get("error") or "t_end" not in r or "t_first" not in r for r in results):
        cell["problems"] = [r.get("error") or "incomplete stream" for r in results]
        return cell
    t0 = min(r["t_send"] for r in results)
    wall = max(r["t_end"] for r in results) - t0
    tokens = sum(r["usage"]["completion_tokens"] for r in results)
    ttft = [r["t_first"] - r["t_send"] for r in results]
    stall_max, stalled = 0.0, 0.0
    for r in results:
        gaps = [b - a for a, b in zip(r["times"], r["times"][1:])]
        if not gaps:
            continue
        median = statistics.median(gaps)
        stall_max = max(stall_max, max(gaps))
        stalled += sum(g for g in gaps if g > 4 * median)
    cell.update(wall_s=round(wall, 4), tokens=tokens, tok_s=round(tokens / wall, 3),
                prompt_tokens=[r["usage"]["prompt_tokens"] for r in results],
                completion_tokens=[r["usage"]["completion_tokens"] for r in results],
                ttft_s=[round(t, 4) for t in ttft], ttft_mean_s=round(statistics.mean(ttft), 4),
                ttft_max_s=round(max(ttft), 4), stall_max_s=round(stall_max, 4),
                ttft_arrivals_mean_s=round(statistics.mean(ttft[1:]), 4) if width > 1 else None,
                tail_s=round(max(r["t_end"] for r in results) - max(r["t_send"] for r in results), 4),
                stalled_s=round(stalled, 4),
                sends=[round(r["t_send"] - t0, 4) for r in results])
    return cell


def passes(port: int, model: str, corpus: str, args: argparse.Namespace) -> list[dict]:
    out, index = [], 0
    for p in range(1 + args.repeats):
        cells = {}
        for width, chars in parse_cells(args.cells):
            cells[f"C{width}x{chars}"] = run_cell(port, model, corpus, index, width, chars,
                                                  args.max_tokens, args.gap, args.interval)
            index += width
        out.append({"warmup": p == 0, "cells": cells})
    return out


def cmd_run(args: argparse.Namespace) -> int:
    runtime = pathlib.Path(args.runtime).resolve()
    share = pathlib.Path(args.share).expanduser()
    corpus = sg.load_corpus(pathlib.Path(args.corpus).expanduser())
    out = pathlib.Path(args.out)
    run_dir = out.parent / (out.stem + "-work")
    if run_dir.exists():
        import shutil
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, mode=0o700)
    env = sg.parse_runtime_env(args.runtime_env)
    sg.check_runtime_env(runtime, env)
    template = ('schema_version = 2\n[storage]\ndata_dir = "{data}"\n'
                f'installed = "{{share}}/{sg.V1_STORE}"\n'
                '[client]\nbind = ["loopback"]\nport = {port}\n'
                + pathlib.Path(args.models_toml).read_text())
    config = run_dir / "node.toml"
    config.write_text(sg.render_config(template, share, run_dir / "data", args.port))
    record = {"label": args.label, "runtime": str(runtime), "runtime_sha256": sg.sha256_file(runtime),
              "runtime_env": env, "models_toml": pathlib.Path(args.models_toml).read_text(),
              "host": sg.host_facts(), "cells": args.cells, "gap_s": args.gap,
              "max_tokens": args.max_tokens}
    service = sg.Service(runtime, config, run_dir, args.port, env)
    try:
        record["ready_s"] = service.wait_ready()
        record["passes"] = passes(args.port, args.model, corpus, args)
    finally:
        record["stop"] = service.stop()
    out.write_text(json.dumps(record, indent=1) + "\n")
    import shutil
    shutil.rmtree(run_dir, ignore_errors=True)
    return 0


def cmd_attach(args: argparse.Namespace) -> int:
    corpus = sg.load_corpus(pathlib.Path(args.corpus).expanduser())
    record = {"label": args.label, "attached_port": args.port, "host": sg.host_facts(),
              "cells": args.cells, "gap_s": args.gap, "max_tokens": args.max_tokens,
              "passes": passes(args.port, args.model, corpus, args)}
    pathlib.Path(args.out).write_text(json.dumps(record, indent=1) + "\n")
    return 0


def cmd_summary(args: argparse.Namespace) -> int:
    rows: dict = {}
    for name in args.files:
        record = json.loads(pathlib.Path(name).read_text())
        for p in record.get("passes", []):
            if p["warmup"]:
                continue
            for cell, c in p["cells"].items():
                # Per pass: each pass has its own prompts and reply lengths.
                key = f"{cell}/p{record['passes'].index(p)}"
                rows.setdefault((record["label"], key), []).append(c)
    for (label, cell), cs in sorted(rows.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        ok = [c for c in cs if not c["problems"]]
        if not ok:
            print(f"{cell:14} {label:10} problems: {cs[0]['problems'][:1]}")
            continue
        def rng(key: str) -> str:
            v = [c[key] for c in ok]
            return f"{statistics.median(v):.3f} ({min(v):.3f}-{max(v):.3f})"
        print(f"{cell:14} {label:10} n={len(ok)} tok_s {rng('tok_s')} wall {rng('wall_s')} "
              f"ttft_mean {rng('ttft_mean_s')} ttft_max {rng('ttft_max_s')} "
              f"stall_max {rng('stall_max_s')} stalled {rng('stalled_s')} "
              f"tokens {sorted({c['tokens'] for c in ok})}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "attach"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--label", default="arm")
        p.add_argument("--cells", default="2x30000,4x30000,2x3700,4x3700")
        p.add_argument("--gap", type=float, default=1.0)
        p.add_argument("--interval", type=float, default=0.0,
                       help="open loop: request k sent k*S seconds after request 0 (else --gap)")
        p.add_argument("--max-tokens", type=int, default=256)
        p.add_argument("--repeats", type=int, default=2)
        p.add_argument("--port", type=int, default=sg.PORT + 7)
        p.add_argument("--corpus", default="~/.local/share/llmp/m36-baselines/inputs/"
                       "corpus-1facc957.md")
        if name == "run":
            p.add_argument("--runtime", required=True)
            p.add_argument("--models-toml", required=True)
            p.add_argument("--share", default="~/.local/share/llmp")
            p.add_argument("--runtime-env", action="append", metavar="NAME=VALUE")
    s = sub.add_parser("summary")
    s.add_argument("files", nargs="+")
    args = ap.parse_args(argv)
    return {"run": cmd_run, "attach": cmd_attach, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
