#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Time to first token after a swap, by part (M6 P5; docs/experiments/m6-p5-swap-pipelining/).

Two models that do not fit together. After both are warm, one client alternates
them: a turn on B, then a request on A that swaps A back in. For each prompt
length A gets a new conversation of that length (`new-<chars>`: page-in, then
the whole prompt's prefill) and, after another turn on B, that conversation's
continuation with a tool result (`cont-<chars>`: its state restored, page-in,
the suffix's prefill). The first request of each server on A is its first load
(`first`: everything of A read, its plans cold). B's own turns swap too; they
are recorded as `b`.

Each request's time to first token is split from the runtime's own records, a
trace capture (D-147) over the server's whole run: its `breakdown` and `paged`
spans (queue, paging, first-token compute, other; bytes read), the swap inside
it (`evict`, `restore`, `page-in`, `setup` and its bytes) and its own prefill
units (the first one's rows and seconds). From those, per request, the most
each candidate of the plan item could take off its time to first token:

- `overlap`: page-in overlapped with the first prefill unit, each layer running
  once its extents are resident: at best min(restore + page-in, first unit)
  comes off (only the first unit runs before every extent is in);
- `setup_par`: the swap's setup (checks, plans and graphs) run beside its reads:
  at best min(setup, restore + page-in);
- `setup_gone`: the setup off the critical path entirely (plans kept or built
  later): at best all of it.

Each bound is TTFT / (TTFT - saving). Counts, times and bytes only (D-014): no
prompt or output text; each server's log is kept beside the record.

    swap_ttft_bench.py run --runtime RT --shape NAME=A_ID,B_ID [--shape ...] --out FILE
                           [--blocks N] [--lengths 2000,8000,32000] [--arms sync,defer] ...
    swap_ttft_bench.py summary FILE
    swap_ttft_bench.py gate FILE --ref sync --arm defer > PAYLOAD   (tools/parity_gate.py's)

Arms are server configurations (ARMS): `base` the build's defaults, `sync`
and `defer` the swap's prewarm inside the swap or deferred to idle time
(`LLMP_DIAGNOSTIC_DEFERRED_PREWARM`, M6 P5). With several, each block runs
every arm, in alternating order (forward, reversed, ...: ABBA).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import statistics
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import speed_gate as sg  # noqa: E402
import switching_bench as sb  # noqa: E402
import warm_gap_bench as wg  # noqa: E402

FORMAT = "llmp-swap-ttft-bench-v1"
ARMS = {"base": {}, "sync": {"LLMP_DIAGNOSTIC_DEFERRED_PREWARM": "0"},
        "defer": {"LLMP_DIAGNOSTIC_DEFERRED_PREWARM": "1"},
        "overlap": {"LLMP_DIAGNOSTIC_PER_LAYER_SWAP_OVERLAP": "1"},
        "drafter_sync": {"LLMP_DIAGNOSTIC_DEFERRED_DRAFTER": "0"},
        "drafter_last": {"LLMP_DIAGNOSTIC_DEFERRED_DRAFTER": "1"}}
GIB = 1 << 30
PREWARM = re.compile(r"model (\S+): prewarmed (\d+) hot plans and (\d+) graphs .* in ([0-9.]+) s")


def node_config(a_id: str, b_id: str, context: int, slots: int, mport: int,
                a_drafter: str | None) -> str:
    keys = {"drafter": a_drafter} if a_drafter else {}
    return sb.node_config(sb.Arm("default", {}, keys, ()), a_id, b_id, context, slots, mport)


def swap_in(trace: dict, alias: str, lo_us: float, hi_us: float) -> dict | None:
    """The swap to `alias` that started inside [lo, hi), with its parts' seconds."""
    swaps = [e for e in trace.get("traceEvents", [])
             if e.get("ph") == "X" and e.get("cat") == "swap" and e.get("name") == "swap"
             and e["args"].get("model") == alias and lo_us <= e["ts"] < hi_us]
    if not swaps:
        return None
    return wg.return_swap({"traceEvents": trace["traceEvents"]}, alias, min(e["ts"] for e in swaps))


def prefill_units(trace: dict, alias: str, lo_us: float, hi_us: float) -> list[dict]:
    """`alias`'s prefill units that started inside [lo, hi), in order: rows and seconds."""
    units = sorted((e for e in trace.get("traceEvents", [])
                    if e.get("ph") == "X" and e.get("cat") == "unit"
                    and e.get("name", "").startswith("prefill")
                    and e["args"].get("model") == alias and lo_us <= e["ts"] < hi_us),
                   key=lambda e: e["ts"])
    return [{"name": e["name"], "rows": e["args"].get("rows", 0), "seconds": e["dur"] * 1e-6}
            for e in units]


def lowerings(trace: dict, lo_us: float, hi_us: float) -> dict:
    """Plan lowerings (`plan` track `lower` spans) that started inside [lo, hi): count and
    seconds."""
    spans = [e for e in trace.get("traceEvents", [])
             if e.get("ph") == "X" and e.get("cat") == "plan" and e.get("name") == "lower"
             and lo_us <= e["ts"] < hi_us]
    return {"count": len(spans), "seconds": sum(e["dur"] for e in spans) * 1e-6}


def prewarm_stall(trace: dict, at_us: float) -> float:
    """Seconds a request arriving at `at` waited for an idle-time prewarm call in flight
    (`plan` track `prewarm` spans, M6 P5b): the call's end past the arrival, 0 if none."""
    ends = [e["ts"] + e["dur"] for e in trace.get("traceEvents", [])
            if e.get("ph") == "X" and e.get("cat") == "plan" and e.get("name") == "prewarm"
            and e["ts"] < at_us < e["ts"] + e["dur"]]
    return (max(ends) - at_us) * 1e-6 if ends else 0.0


def first_unit(units: list[dict]) -> float:
    """The first unit that computes prompt rows (a `prefill` or a wave), else the first."""
    for u in units:
        if u["name"] in ("prefill", "prefill wave") and u["rows"] > 0:
            return u["seconds"]
    return units[0]["seconds"] if units else 0.0


def bounds(r: dict) -> dict:
    """The candidates' gain bounds for one request (see the module's text)."""
    ttft = r["ttft_s"]
    swap = r.get("swap") or {"parts": {}}
    reads = swap["parts"].get("restore", 0.0) + swap["parts"].get("page-in", 0.0)
    setup = swap["parts"].get("setup", 0.0)
    first = first_unit(r.get("units") or [])
    savings = {"overlap": min(reads, first), "setup_par": min(setup, reads),
               "setup_gone": setup}
    out = {"reads_s": reads, "setup_s": setup, "first_unit_s": first}
    for name, s in savings.items():
        out[f"{name}_s"] = s
        out[name] = ttft / (ttft - s) if ttft > s else None
    return out


def run_server(port: int, mport: int, args: argparse.Namespace) -> list[dict]:
    """One server's sequence (both models warm first); each request's record.

    Traces are captured per prompt length (four requests each) so large models
    that leave little MemAvailable (whose default trace ring is MemAvailable/64)
    do not wrap and drop the earliest request breakdowns.
    """
    for i in range(2):  # both models' plans warm, A resident last (B's first turn swaps)
        sb.short(port, "b", sb.WARM_PROMPT + 2 * i)
        sb.short(port, "a", sb.WARM_PROMPT + 2 * i + 1)
    out: list[dict] = []
    index = 100
    for chars in args.lengths:
        plan: list[tuple[str, str]] = []  # (model, case) in the order sent
        sent: list[dict] = []
        sb.trace_start(mport)
        try:
            def turn(alias: str, case: str, messages: list[dict]) -> str:
                reply, usage = wg.chat(port, alias, messages, args.tokens)
                plan.append((alias, case))
                sent.append({"model": alias, "case": case, "usage": usage})
                return reply
            index += 10
            turn("b", "b", wg.opening(index, args.b_prompt_chars))
            a_msgs = wg.opening(index + 1, chars)
            reply = turn("a", f"new-{chars}", a_msgs)
            turn("b", "b", wg.opening(index + 2, args.b_prompt_chars))
            a_msgs += [{"role": "assistant", "content": reply},
                       {"role": "user", "content": "Tool result:\n" +
                        sb.prompt_text(index + 3, args.tool_chars)}]
            turn("a", f"cont-{chars}", a_msgs)
            time.sleep(args.settle)
        finally:
            trace = sb.trace_stop(mport)
        requests = sb.breakdowns(trace)
        if len(requests) != len(plan) or [r["model"] for r in requests] != [m for m, _ in plan]:
            raise RuntimeError(f"breakdowns {[r['model'] for r in requests]} for {plan}")
        out.extend(request_parts(trace, {**r, "case": s["case"], "usage": s["usage"]})
                   for r, s in zip(requests, sent))
    return out


def request_parts(trace: dict, r: dict) -> dict:
    """A request's swap, prefill units, lowerings, problems and bounds from the trace."""
    lo = r["start_s"] * 1e6
    hi = lo + r["wall_s"] * 1e6
    r = {**r, "problems": []}
    r["swap"] = swap_in(trace, r["model"], lo, hi)
    r["units"] = prefill_units(trace, r["model"], lo, hi)
    r["lowered"] = lowerings(trace, lo, lo + r["ttft_s"] * 1e6)
    r["stall_s"] = prewarm_stall(trace, lo)
    if trace.get("otherData", {}).get("dropped", 0):
        r["problems"].append("the trace dropped events")
    if r["swap"] is None:
        r["problems"].append("no swap (the pair fits?)")
    r.update(bounds(r))
    return r


def first_load(port: int, mport: int, args: argparse.Namespace) -> dict:
    """The server's first request on A after B loaded: A's whole closure read, plans cold."""
    sb.short(port, "b", sb.WARM_PROMPT + 9)
    sb.trace_start(mport)
    try:
        _, usage = wg.chat(port, "a", wg.opening(90, args.first_chars), args.tokens)
        time.sleep(args.settle)
    finally:
        trace = sb.trace_stop(mport)
    reqs = [r for r in sb.breakdowns(trace) if r["model"] == "a"]
    if len(reqs) != 1:
        raise RuntimeError(f"first load: {len(reqs)} breakdowns of a")
    return request_parts(trace, {**reqs[0], "case": "first", "usage": usage})


def prewarms(log: pathlib.Path) -> list[dict]:
    out = []
    for line in log.read_text(errors="replace").splitlines():
        if m := PREWARM.search(line):
            out.append({"model": m.group(1), "plans": int(m.group(2)),
                        "graphs": int(m.group(3)), "seconds": float(m.group(4))})
    return out


def cmd_run(args: argparse.Namespace) -> int:
    args.lengths = [int(x) for x in args.lengths.split(",")]
    arms = args.arms.split(",")
    if any(a not in ARMS for a in arms):
        raise SystemExit(f"--arms: each of {sorted(ARMS)}")
    shapes = dict(sb.parse_shape(spec, 0) for spec in args.shape)
    runtime = pathlib.Path(args.runtime).resolve()
    share = pathlib.Path(args.share).expanduser()
    out = pathlib.Path(args.out)
    run_dir = out.parent / (out.stem + "-work")
    record = {"format": FORMAT, "label": args.label, "runtime": str(runtime),
              "runtime_sha256": sg.sha256_file(runtime), "host": sg.host_facts(),
              "shapes": {k: v[:2] for k, v in shapes.items()}, "a_drafter": args.a_drafter,
              "arms": {a: ARMS[a] for a in arms},
              "workload": {k: getattr(args, k) for k in (
                  "blocks", "lengths", "first_chars", "tokens", "b_prompt_chars", "tool_chars",
                  "context", "slots")},
              "blocks": []}
    with open(out, "w") as sink:
        def save() -> None:
            sink.seek(0)
            sink.truncate()
            sink.write(json.dumps(record, indent=1) + "\n")
            sink.flush()
        for block in range(args.blocks):
            for arm, shape in [(a, h) for a in sb.block_order(arms, block) for h in shapes]:
                a_id, b_id, _ = shapes[shape]
                if run_dir.exists():
                    shutil.rmtree(run_dir)
                run_dir.mkdir(parents=True, mode=0o700)
                config = run_dir / "node.toml"
                config.write_text(sg.render_config(
                    node_config(a_id, b_id, args.context, args.slots, args.port + 1,
                                args.a_drafter if shape in args.drafter_shapes else None),
                    share, run_dir / "data", args.port))
                entry = {"block": block, "arm": arm, "shape": shape, "requests": []}
                record["blocks"].append(entry)
                service = sg.Service(runtime, config, run_dir, args.port, ARMS[arm])
                try:
                    entry["ready_s"] = service.wait_ready()
                    entry["requests"].append(first_load(args.port, args.port + 1, args))
                    entry["requests"] += run_server(args.port, args.port + 1, args)
                    for r in entry["requests"]:
                        print(json.dumps({"block": block, "arm": arm, "shape": shape, **{
                            k: r.get(k) for k in ("case", "model", "problems", "ttft_s",
                                                  "reads_s", "setup_s", "first_unit_s", "stall_s",
                                                  "overlap", "setup_par", "setup_gone")}}),
                              flush=True)
                except Exception as e:  # recorded; the next server starts clean
                    entry["error"] = f"{type(e).__name__}: {e}"
                    print(json.dumps({"block": block, "arm": arm, "shape": shape,
                                      "error": entry["error"]}),
                          flush=True)
                finally:
                    entry["stop"] = service.stop()
                    kept = out.parent / f"{out.stem}-b{block}-{arm}-{shape}.log"
                    shutil.copyfile(run_dir / "runtime.log", kept)
                    entry["log"] = str(kept)
                    entry["prewarms"] = prewarms(kept)
                    shutil.rmtree(run_dir, ignore_errors=True)
                save()
    return 0


METRICS = (("ttft_s", 3), ("paging_s", 3), ("reads_s", 3), ("setup_s", 3), ("lower_s", 3),
           ("first_token_s", 3), ("first_unit_s", 3), ("read_gib", 2), ("overlap", 3),
           ("setup_par", 3), ("setup_gone", 3), ("stall_s", 3))


def summary_lines(record: dict) -> list[str]:
    rows: dict[tuple, list[dict]] = {}
    for entry in record["blocks"]:
        for r in entry.get("requests", []):
            if not r["problems"]:
                # The bounds again from the parts (a record keeps them as run).
                r = {**r, **bounds(r), "read_gib": (r["swap"] or {}).get("read_bytes", 0) / GIB,
                     "lower_s": (r.get("lowered") or {}).get("seconds")}
                rows.setdefault((entry["shape"], entry.get("arm", "base"), r["case"]),
                                []).append(r)
    head = ["Shape", "Arm", "Case", "n"] + [name for name, _ in METRICS]
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for (shape, arm, case), reqs in sorted(rows.items()):
        cols = []
        for name, digits in METRICS:
            v = [r.get(name) for r in reqs]
            if any(x is None for x in v):
                cols.append("n/a")
                continue
            cols.append(f"{statistics.mean(v):.{digits}f} [{min(v):.{digits}f}, "
                        f"{max(v):.{digits}f}]")
        lines.append(f"| {shape} | {arm} | {case} | {len(reqs)} | " + " | ".join(cols) + " |")
    for entry in record["blocks"]:
        if entry.get("error"):
            lines.append(f"problem: block {entry['block']} {entry.get('arm', 'base')} "
                         f"{entry['shape']}: {entry['error']}")
        for r in entry.get("requests", []):
            if r["problems"]:
                lines.append(f"problem: block {entry['block']} {entry.get('arm', 'base')} "
                             f"{entry['shape']} {r['case']}: {r['problems']}")
    return lines


def cmd_summary(args: argparse.Namespace) -> int:
    for name in args.files:
        record = json.loads(pathlib.Path(name).read_text())
        if record.get("format") != FORMAT:
            raise SystemExit(f"{name}: not a {FORMAT} record")
        print("\n".join(summary_lines(record)))
    return 0


def gate_payload(record: dict, ref: str, arm: str) -> dict:
    """tools/parity_gate.py's payload: per shape and case, `arm` against `ref` block by block
    (each block ran both), time to first token (`ttft`) and the request's wall time (`wall`,
    the cross-check), both latencies. A case's values in a block are its requests' there."""
    cells: dict[tuple, dict[int, dict[str, list[float]]]] = {}
    for entry in record["blocks"]:
        if entry.get("arm") not in (ref, arm) or entry.get("error"):
            continue
        for r in entry.get("requests", []):
            if r["problems"]:
                continue
            for metric, key in (("ttft", "ttft_s"), ("wall", "wall_s")):
                block = cells.setdefault((entry["shape"], r["case"], metric), {}).setdefault(
                    entry["block"], {ref: [], arm: []})
                block[entry["arm"]].append(r[key])
    out = []
    for (shape, case, metric), blocks in sorted(cells.items()):
        paired = [b for _, b in sorted(blocks.items()) if b[ref] and b[arm]]
        out.append({"name": f"{shape}/{case}/{metric}", "phase": metric if metric == "wall"
                    else "prefill", "metric": "latency", "required": metric == "ttft",
                    "reference": ref, "llmp": [b[arm] for b in paired],
                    "ref": [b[ref] for b in paired]})
    return {"model": f"swap-ttft {arm} vs {ref}", "reference": ref, "cells": out}


def cmd_gate(args: argparse.Namespace) -> int:
    record = json.loads(pathlib.Path(args.file).read_text())
    if record.get("format") != FORMAT:
        raise SystemExit(f"{args.file}: not a {FORMAT} record")
    print(json.dumps(gate_payload(record, args.ref, args.arm), indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--runtime", required=True)
    p.add_argument("--shape", action="append", required=True, metavar="NAME=A_ID,B_ID")
    p.add_argument("--out", required=True)
    p.add_argument("--label", default="p5")
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--lengths", default="2000,8000,32000",
                   help="A's new prompts' characters, comma-separated")
    p.add_argument("--first-chars", type=int, default=8000)
    p.add_argument("--tokens", type=int, default=16, help="each reply's tokens at most")
    p.add_argument("--b-prompt-chars", type=int, default=8000)
    p.add_argument("--tool-chars", type=int, default=1200)
    p.add_argument("--a-drafter", default=None, help="A's drafter artifact (D-089)")
    p.add_argument("--drafter-shapes", default="", type=lambda s: set(filter(None, s.split(","))),
                   help="the shapes whose A takes --a-drafter")
    p.add_argument("--settle", type=float, default=1.0)
    p.add_argument("--context", type=int, default=16384)
    p.add_argument("--slots", type=int, default=2)
    p.add_argument("--port", type=int, default=sg.PORT + 21)
    p.add_argument("--share", default="~/.local/share/llmp")
    p.add_argument("--arms", default="base", help=f"comma-separated, of {sorted(ARMS)}")
    s = sub.add_parser("summary")
    s.add_argument("files", nargs="+")
    g = sub.add_parser("gate")
    g.add_argument("file")
    g.add_argument("--ref", default="sync")
    g.add_argument("--arm", default="defer")
    args = ap.parse_args(argv)
    return {"run": cmd_run, "summary": cmd_summary, "gate": cmd_gate}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
