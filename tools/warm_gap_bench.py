#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""What a warm-back could win in a tool round trip's idle gap (M6 W1; docs/experiments/m6-w1-warm/).

A tool-using client over two models that do not fit together: a chat turn on A
ends, a turn on B follows (the switch displaces part of A), B's turn ends, and
the client spends `--gap` seconds running its tool before it continues A's
conversation (the return switch reads A's displaced extents back). This
measures, per cycle, from the runtime's own records:

- how idle the node is in the gap: a trace capture (D-147) around the cycle,
  the gap being B's response's end to A's return's arrival (their `breakdown`
  spans), and every unit, swap, page-in, page-out, reclaim and state span
  inside it (busy time, the union of their spans clipped to the gap);
- what a warm-back could bring in then: at the gap's start and end, the node's
  status (`GET /llmp/v1/node/status`: its free budget, A's weights resident)
  and A's activation what-if (`POST /llmp/v1/node/what-if`: the bytes A's
  return would read and restore, and the room past the budget it needs). Only
  free room is spare headroom (a warm-back never evicts cache to warm, D-007),
  so the warmable bytes are the lesser of the bytes to come back and the free
  room;
- what those bytes cost the return today: A's return's breakdown (its time to
  first token, paging, bytes read) and its swap's `restore` and `page-in`
  parts, whose rate prices the warmable bytes. The bound a warm-back could
  reach is A's TTFT over its TTFT less that price.

    warm_gap_bench.py run --runtime RT --shape NAME=A_ID,B_ID [--shape ...] --out FILE
                          [--blocks N] [--cycles N] [--gap S] ...
    warm_gap_bench.py summary FILE

Every turn is a greedy chat completion (`/v1/chat/completions`) whose reply
ends at `--tokens`; the conversation's state is retained as a real client's is
(its continuation reuses it). Its replies are held in memory for the
continuation only: counts, times and bytes are recorded, never prompt or
output text (D-014).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import statistics
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import speed_gate as sg  # noqa: E402
import switching_bench as sb  # noqa: E402

FORMAT = "llmp-warm-gap-bench-v1"
GIB = 1 << 30
# Spans that use the GPU or the SSD (or the driver) inside the gap.
BUSY_CATEGORIES = ("unit", "swap", "page-in", "page-out", "reclaim", "state")


def node_config(a_id: str, b_id: str, context: int, slots: int, mport: int) -> str:
    return sb.node_config(sb.Arm("default", {}, {}, ()), a_id, b_id, context, slots, mport)


def chat(port: int, alias: str, messages: list[dict], tokens: int) -> tuple[str, dict]:
    status, body = sb.request_json(port, "POST", "/v1/chat/completions", {
        "model": alias, "messages": messages, "max_tokens": tokens, "temperature": 0},
        timeout=900)
    if status != 200:
        raise RuntimeError(f"chat on {alias}: HTTP {status} {body[:300]!r}")
    reply = json.loads(body)
    return reply["choices"][0]["message"].get("content") or "", reply.get("usage", {})


def opening(index: int, chars: int) -> list[dict]:
    return [{"role": "system", "content": "You are a coding agent. Use the tool results."},
            {"role": "user", "content": sb.prompt_text(index, chars)}]


def node_status(mport: int) -> dict:
    status, body = sb.request_json(mport, "GET", "/llmp/v1/node/status")
    if status != 200:
        raise RuntimeError(f"node status: HTTP {status} {body[:200]!r}")
    return json.loads(body)


def what_if(mport: int, alias: str) -> dict:
    status, body = sb.request_json(mport, "POST", "/llmp/v1/node/what-if", {"model": alias})
    if status != 200:
        raise RuntimeError(f"what-if {alias}: HTTP {status} {body[:200]!r}")
    return json.loads(body)


def snapshot(mport: int, alias: str) -> dict:
    """The node's free room, A's weights and state, and A's activation what-if (bytes only)."""
    s = node_status(mport)
    model = next(m for m in s["models"] if m["model"] == alias)
    w = what_if(mport, alias)
    return {"free_bytes": s["node"]["free_bytes"], "budget_bytes": s["node"]["budget_bytes"],
            "idle_bytes": s["node"]["occupancy"]["idle_bytes"],
            "weight_bytes": model["weight_bytes"],
            "weight_resident_bytes": model["weight_resident_bytes"],
            "state_resident_bytes": model.get("state_resident_bytes", 0),
            "state_spilled_bytes": model.get("state_spilled_bytes", 0),
            "path": w["path"], "read_bytes": w["read_bytes"], "restore_bytes": w["restore_bytes"],
            "create_bytes": w["create_bytes"], "need_bytes": w["need_bytes"], "out": w["out"]}


def union_within(spans: list[tuple[float, float]], lo: float, hi: float) -> float:
    """The length of the union of [start, end) spans clipped to [lo, hi)."""
    clipped = sorted((max(s, lo), min(e, hi)) for s, e in spans if e > lo and s < hi)
    total, end = 0.0, lo
    for s, e in clipped:
        if e <= end:
            continue
        total += e - max(s, end)
        end = e
    return total


def gap_activity(trace: dict, lo_us: float, hi_us: float) -> dict:
    """What ran inside the gap [lo, hi) (microseconds, the capture's clock): busy seconds by
    category (the union of its spans) and in all, and the spans' count."""
    by: dict[str, list[tuple[float, float]]] = {}
    for event in trace.get("traceEvents", []):
        if event.get("ph") != "X" or event.get("cat") not in BUSY_CATEGORIES:
            continue
        by.setdefault(event["cat"], []).append((event["ts"], event["ts"] + event["dur"]))
    every = [s for spans in by.values() for s in spans]
    return {"gap_s": (hi_us - lo_us) * 1e-6,
            "busy_s": union_within(every, lo_us, hi_us) * 1e-6,
            "busy_by_s": {cat: union_within(spans, lo_us, hi_us) * 1e-6
                          for cat, spans in sorted(by.items())},
            "spans": sum(1 for s, e in every if e > lo_us and s < hi_us)}


def return_swap(trace: dict, alias: str, after_us: float) -> dict | None:
    """The first swap to `alias` at or after `after_us`, with its parts' seconds."""
    swaps = [e for e in trace.get("traceEvents", [])
             if e.get("ph") == "X" and e.get("cat") == "swap" and e.get("name") == "swap"
             and e["args"].get("model") == alias and e["ts"] >= after_us]
    if not swaps:
        return None
    s = min(swaps, key=lambda e: e["ts"])
    lo, hi = s["ts"], s["ts"] + s["dur"]
    parts = {}
    for e in trace["traceEvents"]:
        if (e.get("ph") == "X" and e.get("cat") == "swap"
                and e.get("name") in ("evict", "restore", "page-in", "setup")
                and lo <= e["ts"] <= hi and e["args"].get("model") == alias):
            parts[e["name"]] = parts.get(e["name"], 0.0) + e["dur"] * 1e-6
    return {"seconds": s["dur"] * 1e-6, "read_bytes": s["args"].get("read_bytes", 0),
            "spilled_bytes": s["args"].get("spilled_bytes", 0),
            "reloaded_bytes": s["args"].get("reloaded_bytes", 0), "parts": parts}


def cycle_metrics(gap: dict, start: dict, ret: dict, swap: dict | None) -> dict:
    """The cycle's decision numbers. `start` is the snapshot at the gap's start, `ret` A's
    return's breakdown, `swap` its return swap. The return's read rate is its swap's bytes
    read over its `restore` and `page-in` parts; the warmable bytes are the lesser of the
    bytes A's return reads or restores and the free room; their price at that rate is the
    most a warm-back could take from A's time to first token (`gain_bound`)."""
    back = start["read_bytes"] + start["restore_bytes"]
    warmable = min(back, max(start["free_bytes"] or 0, 0))
    moving_s = (swap["parts"].get("restore", 0.0) + swap["parts"].get("page-in", 0.0)
                if swap else 0.0)
    read = swap["read_bytes"] if swap else 0
    rate = read / moving_s if moving_s > 0 and read > 0 else None
    # No measured rate prices nothing: the bound is unknown, never 1.0.
    price_s = 0.0 if warmable == 0 else (warmable / rate if rate else None)
    # The counterfactual: every byte to come back warmed (which would evict B's cache).
    price_all_s = 0.0 if back == 0 else (back / rate if rate else None)
    ttft = ret["ttft_s"]
    return {"gap_s": gap["gap_s"], "idle_s": gap["gap_s"] - gap["busy_s"],
            "busy_s": gap["busy_s"], "back_bytes": back, "free_bytes": start["free_bytes"],
            "warmable_bytes": warmable,
            "gap_read_bytes": None if rate is None else rate * (gap["gap_s"] - gap["busy_s"]),
            "rate_bytes_per_s": rate, "price_s": price_s, "a_ttft_s": ttft,
            "a_paging_s": ret["paging_s"], "a_read_bytes": ret["read_bytes"],
            "swap_s": swap["seconds"] if swap else 0.0,
            "gain_bound": (ttft / (ttft - price_s)
                           if price_s is not None and ttft > price_s else None),
            "price_all_s": price_all_s,
            "gain_all": (ttft / (ttft - price_all_s)
                         if price_all_s is not None and ttft > price_all_s else None)}


def run_cycle(port: int, mport: int, index: int, args: argparse.Namespace) -> dict:
    """One cycle: A's turn, B's turn, the tool gap, A's continuation (its return)."""
    record: dict = {"index": index, "problems": []}
    a_msgs = opening(index, args.a_prompt_chars)
    reply, usage = chat(port, "a", a_msgs, args.tokens)
    record["a_first_usage"] = usage
    sb.trace_start(mport)
    try:
        _, usage = chat(port, "b", opening(index + 1, args.b_prompt_chars), args.tokens)
        record["b_usage"] = usage
        time.sleep(args.settle)  # B's request retired and its spans recorded
        record["start"] = snapshot(mport, "a")
        time.sleep(max(args.gap - 2 * args.settle, 0.0))
        record["end"] = snapshot(mport, "a")
        time.sleep(args.settle)
        a_msgs += [{"role": "assistant", "content": reply},
                   {"role": "user", "content": "Tool result:\n" +
                    sb.prompt_text(index + 2, args.tool_chars)}]
        _, usage = chat(port, "a", a_msgs, args.tokens)
        record["a_return_usage"] = usage
        time.sleep(args.settle)
    finally:
        trace = sb.trace_stop(mport)
    if trace.get("otherData", {}).get("dropped", 0):
        record["problems"].append("the trace dropped events")
    requests = sb.breakdowns(trace)
    b = [r for r in requests if r["model"] == "b"]
    a = [r for r in requests if r["model"] == "a"]
    if len(b) != 1 or len(a) != 1:
        record["problems"].append(f"breakdowns {[r['model'] for r in requests]}")
        return record
    b_end_us = (b[0]["start_s"] + b[0]["wall_s"]) * 1e6
    a_start_us = a[0]["start_s"] * 1e6
    record["gap"] = gap_activity(trace, b_end_us, a_start_us)
    record["a_return"] = a[0]
    record["b"] = b[0]
    record["swap"] = return_swap(trace, "a", a_start_us)
    record["node_swaps"] = sb.node_swaps(trace)
    if record["swap"] is None:
        record["problems"].append("A's return did not swap (the pair fits?)")
    if not any(e.get("cat") == "unit" for e in trace.get("traceEvents", [])):
        record["problems"].append("no unit span in the capture: GPU idleness is unproven")
    if not record["problems"]:
        record.update(cycle_metrics(record["gap"], record["start"], a[0], record["swap"]))
    return record


def cmd_run(args: argparse.Namespace) -> int:
    shapes = dict(sb.parse_shape(spec, 0) for spec in args.shape)
    runtime = pathlib.Path(args.runtime).resolve()
    share = pathlib.Path(args.share).expanduser()
    out = pathlib.Path(args.out)
    run_dir = out.parent / (out.stem + "-work")
    record = {"format": FORMAT, "label": args.label, "runtime": str(runtime),
              "runtime_sha256": sg.sha256_file(runtime), "host": sg.host_facts(),
              "shapes": {k: v[:2] for k, v in shapes.items()},
              "workload": {k: getattr(args, k) for k in (
                  "blocks", "cycles", "gap", "tokens", "a_prompt_chars", "b_prompt_chars",
                  "tool_chars", "context", "slots")},
              "blocks": []}
    with open(out, "w") as sink:
        def save() -> None:
            sink.seek(0)
            sink.truncate()
            sink.write(json.dumps(record, indent=1) + "\n")
            sink.flush()
        for block in range(args.blocks):
            for shape, (a_id, b_id, _) in shapes.items():
                if run_dir.exists():
                    shutil.rmtree(run_dir)
                run_dir.mkdir(parents=True, mode=0o700)
                config = run_dir / "node.toml"
                config.write_text(sg.render_config(
                    node_config(a_id, b_id, args.context, args.slots, args.port + 1),
                    share, run_dir / "data", args.port))
                entry = {"block": block, "shape": shape, "cycles": []}
                record["blocks"].append(entry)
                service = sg.Service(runtime, config, run_dir, args.port, {})
                try:
                    entry["ready_s"] = service.wait_ready()
                    for i in range(2):  # both models' plans warm, A resident last
                        sb.short(args.port, "b", sb.WARM_PROMPT + 2 * i)
                        sb.short(args.port, "a", sb.WARM_PROMPT + 2 * i + 1)
                    for cycle in range(args.cycles):
                        # The same prompts in every block (index by cycle).
                        entry["cycles"].append(run_cycle(args.port, args.port + 1,
                                                         100 * (cycle + 1), args))
                        c = entry["cycles"][-1]
                        print(json.dumps({"block": block, "shape": shape, "cycle": cycle,
                                          **{k: v for k, v in c.items() if k in (
                                              "problems", "gap_s", "idle_s", "back_bytes",
                                              "free_bytes", "warmable_bytes", "price_s",
                                              "a_ttft_s", "gain_bound")}}), flush=True)
                except Exception as e:  # recorded; the next server starts clean
                    entry["error"] = f"{type(e).__name__}: {e}"
                    print(json.dumps({"block": block, "shape": shape, "error": entry["error"]}),
                          flush=True)
                finally:
                    entry["stop"] = service.stop()
                    kept = out.parent / f"{out.stem}-b{block}-{shape}.log"
                    shutil.copyfile(run_dir / "runtime.log", kept)
                    entry["log"] = str(kept)
                    shutil.rmtree(run_dir, ignore_errors=True)
                save()
    return 0


METRICS = (("gap_s", 1, 2), ("idle_s", 1, 2), ("back_bytes", GIB, 2), ("free_bytes", GIB, 2),
           ("warmable_bytes", GIB, 2), ("rate_bytes_per_s", GIB, 2), ("price_s", 1, 3),
           ("a_ttft_s", 1, 3), ("a_paging_s", 1, 3), ("gain_bound", 1, 4),
           ("price_all_s", 1, 3), ("gain_all", 1, 3))


def summary_lines(record: dict) -> list[str]:
    rows: dict[str, list[dict]] = {}
    for entry in record["blocks"]:
        for c in entry.get("cycles", []):
            if not c["problems"]:
                rows.setdefault(entry["shape"], []).append(c)
    head = ["Shape", "n"] + [name for name, _, _ in METRICS]
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for shape, cycles in sorted(rows.items()):
        cols = []
        for name, scale, digits in METRICS:
            v = [c[name] for c in cycles]
            if any(x is None for x in v):
                cols.append("n/a")
                continue
            v = [x / scale for x in v]
            cols.append(f"{statistics.mean(v):.{digits}f} [{min(v):.{digits}f}, "
                        f"{max(v):.{digits}f}]")
        lines.append(f"| {shape} | {len(cycles)} | " + " | ".join(cols) + " |")
    for entry in record["blocks"]:
        if entry.get("error"):
            lines.append(f"problem: block {entry['block']} {entry['shape']}: {entry['error']}")
        for c in entry.get("cycles", []):
            if c["problems"]:
                lines.append(f"problem: block {entry['block']} {entry['shape']} cycle "
                             f"{c['index']}: {c['problems']}")
    return lines


def cmd_summary(args: argparse.Namespace) -> int:
    for name in args.files:
        record = json.loads(pathlib.Path(name).read_text())
        if record.get("format") != FORMAT:
            raise SystemExit(f"{name}: not a {FORMAT} record")
        print("\n".join(summary_lines(record)))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--runtime", required=True)
    p.add_argument("--shape", action="append", required=True, metavar="NAME=A_ID,B_ID")
    p.add_argument("--out", required=True)
    p.add_argument("--label", default="w1")
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--cycles", type=int, default=2)
    p.add_argument("--gap", type=float, default=10.0,
                   help="seconds from B's reply to A's continuation (the tool's round trip)")
    p.add_argument("--tokens", type=int, default=64, help="each reply's tokens at most")
    p.add_argument("--a-prompt-chars", type=int, default=8000)
    p.add_argument("--b-prompt-chars", type=int, default=8000)
    p.add_argument("--tool-chars", type=int, default=1200)
    p.add_argument("--settle", type=float, default=1.0)
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--slots", type=int, default=2)
    p.add_argument("--port", type=int, default=sg.PORT + 19)
    p.add_argument("--share", default="~/.local/share/llmp")
    s = sub.add_parser("summary")
    s.add_argument("files", nargs="+")
    args = ap.parse_args(argv)
    return {"run": cmd_run, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
