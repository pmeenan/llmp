#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""B-while-A under each switching policy (M6 S3; docs/experiments/switching-policies/).

One user's agent is busy on model A when C requests for model B arrive. Each
cell starts C requests for A (C = 1 or 2), waits until every one has streamed
its first token, waits `--arrival` seconds more, then sends C requests for B,
and runs all of them to their ends. Every request is a literal completion
(`/v1/completions`, greedy, `ignore_eos`), so each one's work is the same
number of tokens in every arm. The numbers come from the runtime's own request
breakdown (M6 S2, docs/runtime-serving.md "Request breakdown"): a trace capture
(D-147) is started before the cell and stopped after it, and each request's
`breakdown` and `paged` spans give its parts, its time to first token, its
wall time and the bytes it paged. The client's clock is kept as a cross-check.

An arm is a server configuration: `[client]` keys, keys for A's
`[models.a]` table (a per-alias override), diagnostic switches, and the cells
it runs (each a concurrency and A's and B's request classes,
`llmp-request-class`). A shape is a pair of artifacts: one whose two models do
not fit together (a switch pages) and one whose do. One server per arm, shape
and block; the blocks alternate the arms' order (forward, reversed, forward, ...).

    switching_bench.py arms                       the built-in arms and cells
    switching_bench.py run --runtime RT --shape NAME=A_ID,B_ID[,A_TOKENS] [--shape ...]
                           --out FILE [--arms rtc,ts,pa,guards] [--blocks N]
                           [--a-tokens N] [--b-tokens N] ...
    switching_bench.py summary FILE               per shape, arm and cell: mean [min, max]

Another arm is one more entry in ARMS. The node's paging (bytes and swaps)
comes from the capture's `swap` spans, one a swap: a swap shared by a cohort's
C members is in each member's breakdown, so the requests' own byte counts are
reported apart (a per-request sum counts a C2 swap twice). Counts, times and
bytes only are recorded (D-014): no prompt or output text. Each
server's own log (which holds none either by default) is kept beside the
record, `<out stem>-b<block>-<shape>-<arm>.log`.
"""

from __future__ import annotations

import argparse
import dataclasses
import http.client
import json
import pathlib
import shutil
import statistics
import sys
import threading
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import speed_gate as sg  # noqa: E402

FORMAT = "llmp-switching-bench-v1"


@dataclasses.dataclass(frozen=True)
class Cell:
    name: str
    c: int                       # requests of each model
    a_class: str = "interactive"  # llmp-request-class of A's requests
    b_class: str = "interactive"


CELLS = {cell.name: cell for cell in (
    Cell("c1", 1),
    Cell("c2", 2),
    Cell("c1-a-bg", 1, a_class="background"),
    Cell("c2-a-bg", 2, a_class="background"),
    Cell("c1-b-bg", 1, b_class="background"),
)}


@dataclasses.dataclass(frozen=True)
class Arm:
    name: str
    client: dict            # [client] keys
    a_keys: dict            # [models.a] keys beyond the shape's (a per-alias override)
    cells: tuple[str, ...]


ARMS = {arm.name: arm for arm in (
    Arm("rtc", {"switching_policy": "run_to_completion"}, {}, ("c1", "c2")),
    Arm("ts", {"switching_policy": "time_slicing"}, {}, ("c1",)),
    # The default: priority-aware, quantum 30 s, minimum run 5 s, bound 60 s.
    Arm("pa", {}, {}, ("c1", "c2", "c1-a-bg", "c2-a-bg")),
    # The guards beside the default: A's own quantum (a per-alias override)
    # and a node starvation bound short enough that a background B reaches it
    # while A still runs.
    Arm("guards", {"starvation_bound_seconds": 20}, {"model_turn_seconds": 10},
        ("c1", "c1-b-bg")),
)}


def block_order(arms: list[str], block: int) -> list[str]:
    """Alternating blocks: the arms forward in even blocks, reversed in odd ones."""
    return list(arms) if block % 2 == 0 else list(reversed(arms))


def toml_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(str(value))


def node_config(arm: Arm, a_id: str, b_id: str, context: int, slots: int, mport: int) -> str:
    """The node configuration with {share}, {data} and {port} left to fill."""
    lines = ['schema_version = 2', '[storage]', 'data_dir = "{data}"',
             f'installed = "{{share}}/{sg.V1_STORE}"', '[client]', 'bind = ["loopback"]',
             'port = {port}']
    lines += [f"{k} = {toml_value(v)}" for k, v in sorted(arm.client.items())]
    lines += ['[management]', 'bind = ["loopback"]', f'port = {mport}']
    for alias, artifact, extra in (("a", a_id, arm.a_keys), ("b", b_id, {})):
        lines += [f"[models.{alias}]", f'artifact = "{artifact}"', f"context = {context}",
                  f"max_slots = {slots}"]
        lines += [f"{k} = {toml_value(v)}" for k, v in sorted(extra.items())]
    return "\n".join(lines) + "\n"


def prompt_text(index: int, chars: int) -> str:
    """A distinct synthetic prompt: its leading number keeps any two from sharing a prefix."""
    words = ("the quick brown fox jumps over the lazy dog while the river runs past "
             "seven quiet mills and a lantern burns in the window of the ferry house ")
    text = f"Request {index}. Continue this text without end:\n"
    while len(text) < chars:
        text += words
    return text[:chars]


# ------------------------------------------------------------------ HTTP


def request_json(port: int, method: str, path: str, body: dict | None = None,
                 timeout: float = 120) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        headers = {"Content-Type": "application/json"} if body is not None else {}
        conn.request(method, path, json.dumps(body).encode() if body is not None else None,
                     headers)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def stream_completion(port: int, body: dict, cls: str, first: threading.Event) -> dict:
    """One streamed literal completion: client-clock send, first text, end; usage."""
    record: dict = {"error": None}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
    try:
        conn.connect()
        record["t_send"] = time.monotonic()
        conn.request("POST", "/v1/completions", json.dumps(body).encode(),
                     {"Content-Type": "application/json", "llmp-request-class": cls})
        response = conn.getresponse()
        if response.status != 200:
            record["error"] = f"HTTP {response.status}: {response.read()[:300]!r}"
            return record
        for raw in response:
            line = raw.strip()
            if not line.startswith(b"data: "):
                continue  # keepalives and llmp-progress comments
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
                record.setdefault("t_chunk", now)
                if choice.get("text") and "t_first" not in record:
                    record["t_first"] = now
                    first.set()
        if "t_first" not in record and "t_chunk" in record:
            # Tokens that render no text (a special token after an ignored end of
            # sequence): its first chunk stands in, and the record says so.
            record["t_first"] = record["t_chunk"]
            record["no_text"] = True
        for key in ("t_first", "t_end", "usage"):
            if key not in record:
                record["error"] = f"the stream ended without {key}"
    except Exception as e:  # recorded with the cell
        record["error"] = f"{type(e).__name__}: {e}"
    finally:
        first.set()  # an error also releases the waiting arrivals
        conn.close()
    return record


def completion_body(alias: str, index: int, chars: int, tokens: int) -> dict:
    return {"model": alias, "prompt": prompt_text(index, chars), "max_tokens": tokens,
            "temperature": 0, "ignore_eos": True, "stream": True,
            "stream_options": {"include_usage": True}}


def short(port: int, alias: str, index: int) -> None:
    """A short request to make `alias` resident and its plans warm."""
    first = threading.Event()
    record = stream_completion(port, completion_body(alias, index, 400, 8), "interactive", first)
    if record["error"]:
        raise RuntimeError(f"warm-up request for {alias}: {record['error']}")


# ---------------------------------------------------------------- trace


def trace_start(mport: int) -> None:
    status, body = request_json(mport, "POST", "/llmp/v1/trace/start", {})
    if status != 200:
        raise RuntimeError(f"trace start: HTTP {status} {body[:200]!r}")


def trace_stop(mport: int) -> dict:
    status, body = request_json(mport, "POST", "/llmp/v1/trace/stop", {})
    if status != 200:
        raise RuntimeError(f"trace stop: HTTP {status} {body[:200]!r}")
    stopped = json.loads(body)
    name = stopped.get("name") or pathlib.Path(stopped.get("file", "")).name
    if not name:
        raise RuntimeError(f"trace stop named no file: {body[:200]!r}")
    status, data = request_json(mport, "GET", f"/llmp/v1/trace/files/{name}", timeout=600)
    if status != 200:
        raise RuntimeError(f"trace fetch: HTTP {status}")
    request_json(mport, "DELETE", f"/llmp/v1/trace/files/{name}", {})
    return json.loads(data)


def breakdowns(trace: dict) -> list[dict]:
    """Each request's breakdown from its `breakdown` and `paged` spans (one pair a request,
    both from its arrival to its end): seconds, counts and bytes, by model. Requests of one
    model that arrived and ended in the same microsecond (C requests taken up and retired
    together) are paired in order: every metric below is a mean or a sum over a model's
    requests, so which of them a pair's halves came from changes nothing."""
    spans: dict[tuple, dict[str, list]] = {}
    for event in trace.get("traceEvents", []):
        if event.get("ph") != "X" or event.get("name") not in ("breakdown", "paged"):
            continue
        args = event.get("args", {})
        key = (args.get("model"), event["ts"], event["dur"])
        spans.setdefault(key, {"breakdown": [], "paged": []})[event["name"]].append(args)
    out = []
    us = 1e-6
    for (model, ts, dur), halves in sorted(spans.items(), key=lambda kv: kv[0][1]):
        if len(halves["breakdown"]) != len(halves["paged"]):
            raise ValueError(f"a request of {model} at {ts} has one of its two spans only")
        for parts, paged in zip(halves["breakdown"], halves["paged"]):
            out.append({
                "model": model, "start_s": ts * us, "wall_s": dur * us,
                "queue_s": parts["queue_us"] * us, "paging_s": parts["paging_us"] * us,
                "first_token_s": parts["first_token_us"] * us,
                "compute_s": parts["compute_us"] * us, "paused_s": parts["paused_us"] * us,
                "other_s": parts["other_us"] * us, "restore_s": paged["restore_us"] * us,
                "ttft_s": paged["ttft_us"] * us, "pauses": parts["pauses"],
                "swaps": parts["swaps"], "read_bytes": paged["read_bytes"],
                "written_bytes": paged["written_bytes"]})
    return out


def node_swaps(trace: dict) -> list[dict]:
    """The node's swaps in the capture (`swap` spans on the swap track, one a swap, failed
    ones included): to and from which model, bytes read and state spilled."""
    out = []
    for event in trace.get("traceEvents", []):
        if (event.get("ph") != "X" or event.get("cat") != "swap"
                or event.get("name") not in ("swap", "swap (failed)")):
            continue
        args = event.get("args", {})
        out.append({"to": args.get("model"), "from": args.get("detail"),
                    "failed": event["name"] != "swap", "seconds": event["dur"] * 1e-6,
                    "read_bytes": args.get("read_bytes", 0),
                    "spilled_bytes": args.get("spilled_bytes", 0)})
    return out


def cell_metrics(requests: list[dict], swaps: list[dict] | None) -> dict:
    """The cell's numbers from its requests' breakdowns: B's time to first token and
    completion (means), A's added completion time (its paging and paused time: what a
    switch added to work that would otherwise have run alone), all work's wall time;
    and from the node's swap spans the bytes the node paged (read and spilled) and its
    swaps. A record without swap spans (an older one) has no node bytes (None)."""
    a = [r for r in requests if r["model"] == "a"]
    b = [r for r in requests if r["model"] == "b"]
    if not a or not b:
        raise ValueError("a cell needs requests of both models")
    start = min(r["start_s"] for r in requests)
    end = max(r["start_s"] + r["wall_s"] for r in requests)
    mean = statistics.mean
    return {
        "b_ttft_s": mean(r["ttft_s"] for r in b),
        "b_done_s": mean(r["wall_s"] for r in b),
        "a_added_s": mean(r["paging_s"] + r["paused_s"] for r in a),
        "a_done_s": mean(r["wall_s"] for r in a),
        "b_queue_s": mean(r["queue_s"] for r in b),
        "b_paging_s": mean(r["paging_s"] for r in b),
        "a_paging_s": mean(r["paging_s"] for r in a),
        "a_paused_s": mean(r["paused_s"] for r in a),
        # A's own device work (through its first token and after): the same tokens in
        # every arm, so a difference here is the model's, not the policy's.
        "a_compute_s": mean(r["first_token_s"] + r["compute_s"] for r in a),
        "wall_s": end - start,
        # The wall time less A's own work: what B and the switches added to the cell,
        # free of any run-to-run spread in A's decode rate.
        "wall_less_a_s": end - start - mean(r["first_token_s"] + r["compute_s"] for r in a),
        "paged_bytes": (None if swaps is None else
                        sum(s["read_bytes"] + s["spilled_bytes"] for s in swaps)),
        "swaps": None if swaps is None else len(swaps),
        # Each request's own count: a swap shared by C members is in all C of them.
        "request_paged_bytes": sum(r["read_bytes"] + r["written_bytes"] for r in requests),
        "a_pauses": sum(r["pauses"] for r in a),
    }


# ------------------------------------------------------------------ run


# A cell's prompts are the same in every arm and block (A's i-th request always reads
# prompt A_PROMPT + i): a model's decode rate can depend on what it generates, and the
# arms must differ only by policy. The literal route reuses no prefix, so a prompt seen
# before gains nothing.
A_PROMPT = 1000
B_PROMPT = 2000
WARM_PROMPT = 10000


def run_cell(port: int, mport: int, cell: Cell, a_tokens: int,
             args: argparse.Namespace) -> dict:
    """One B-while-A cell: C requests of A, then (once all stream) C of B, `arrival` later."""
    record: dict = {"cell": cell.name, "c": cell.c, "a_class": cell.a_class,
                    "b_class": cell.b_class, "problems": []}
    trace_start(mport)
    results: list[dict] = [{} for _ in range(2 * cell.c)]
    firsts = [threading.Event() for _ in range(2 * cell.c)]
    threads = []

    def one(i: int, alias: str, prompt: int, cls: str, chars: int, tokens: int) -> None:
        results[i].update(stream_completion(
            port, completion_body(alias, prompt, chars, tokens), cls, firsts[i]))

    for i in range(cell.c):
        threads.append(threading.Thread(target=one, args=(
            i, "a", A_PROMPT + i, cell.a_class, args.a_prompt_chars, a_tokens)))
        threads[-1].start()
    for i in range(cell.c):
        firsts[i].wait(timeout=3600)
    time.sleep(args.arrival)
    for i in range(cell.c, 2 * cell.c):
        threads.append(threading.Thread(target=one, args=(
            i, "b", B_PROMPT + i - cell.c, cell.b_class, args.b_prompt_chars, args.b_tokens)))
        threads[-1].start()
    for t in threads:
        t.join()
    # The driver records a request's spans just after its response's end reaches the
    # client: give the last one time to land before the capture stops.
    time.sleep(args.settle)
    finish_cell(record, cell, results, trace_stop(mport), a_tokens, args.b_tokens)
    return record


def finish_cell(record: dict, cell: Cell, results: list[dict], trace: dict, a_tokens: int,
                b_tokens: int) -> None:
    """A cell's record from its clients' results and its capture. A problem (a failed or
    short request, a dropped event, a missing or lone span) is recorded and leaves the
    cell without metrics: that cell is discarded, the arm goes on."""
    dropped = trace.get("otherData", {}).get("dropped", 0)
    for i, r in enumerate(results):
        want = a_tokens if i < cell.c else b_tokens
        if r.get("error"):
            record["problems"].append(r["error"])
        elif r["usage"].get("completion_tokens") != want:
            record["problems"].append(f"request {i}: {r['usage'].get('completion_tokens')} tokens, "
                                      f"not {want}")
    if dropped:
        record["problems"].append(f"the trace dropped {dropped} events")
    try:
        requests = breakdowns(trace)
    except ValueError as e:
        record["problems"].append(str(e))
        return
    if sorted(r["model"] for r in requests) != ["a"] * cell.c + ["b"] * cell.c:
        record["problems"].append(f"breakdowns for {[r['model'] for r in requests]}")
    record["requests"] = requests
    record["node_swaps"] = node_swaps(trace)
    if not record["problems"]:
        record.update(cell_metrics(requests, record["node_swaps"]))
        t0 = min(r["t_send"] for r in results)
        a, b = results[:cell.c], results[cell.c:]
        record["client"] = {
            "wall_s": max(r["t_end"] for r in results) - t0,
            "b_ttft_s": statistics.mean(r["t_first"] - r["t_send"] for r in b),
            "b_done_s": statistics.mean(r["t_end"] - r["t_send"] for r in b),
            "a_done_s": statistics.mean(r["t_end"] - r["t_send"] for r in a),
            "b_sent_s": statistics.mean(r["t_send"] - t0 for r in b)}


def parse_shape(spec: str, a_tokens: int) -> tuple[str, tuple[str, str, int]]:
    """NAME=A_ID,B_ID[,A_TOKENS]: a pair of v1 artifacts, and A's tokens a request for it
    (each pair's A decodes at its own rate; its work should outlast the quantum)."""
    name, _, rest = spec.partition("=")
    parts = rest.split(",")
    if not name or len(parts) not in (2, 3) or any(len(p) != 64 for p in parts[:2]):
        raise SystemExit(f"--shape {spec!r}: NAME=A_ID,B_ID[,A_TOKENS] (64-digit v1 IDs)")
    tokens = int(parts[2]) if len(parts) == 3 else a_tokens
    return name, (parts[0], parts[1], tokens)


def cmd_run(args: argparse.Namespace) -> int:
    arms = ARMS
    chosen = args.arms.split(",")
    for name in chosen:
        if name not in arms:
            raise SystemExit(f"--arms: no arm {name!r} ({', '.join(arms)})")
    shapes = dict(parse_shape(spec, args.a_tokens) for spec in args.shape)
    runtime = pathlib.Path(args.runtime).resolve()
    share = pathlib.Path(args.share).expanduser()
    out = pathlib.Path(args.out)
    run_dir = out.parent / (out.stem + "-work")
    record = {"format": FORMAT, "label": args.label, "runtime": str(runtime),
              "runtime_sha256": sg.sha256_file(runtime), "host": sg.host_facts(),
              "shapes": shapes, "arms": {n: dataclasses.asdict(arms[n]) for n in chosen},
              "workload": {k: getattr(args, k) for k in (
                  "a_tokens", "b_tokens", "a_prompt_chars", "b_prompt_chars", "arrival",
                  "context", "slots", "blocks")},
              "blocks": []}
    index = WARM_PROMPT  # warm-ups: prompts of their own
    with open(out, "w") as sink:
        def save() -> None:
            sink.seek(0)
            sink.truncate()
            sink.write(json.dumps(record, indent=1) + "\n")
            sink.flush()
        for block in range(args.blocks):
            for shape, (a_id, b_id, a_tokens) in shapes.items():
                for name in block_order(chosen, block):
                    arm = arms[name]
                    if run_dir.exists():
                        shutil.rmtree(run_dir)
                    run_dir.mkdir(parents=True, mode=0o700)
                    template = node_config(arm, a_id, b_id, args.context, args.slots,
                                           args.port + 1)
                    config = run_dir / "node.toml"
                    config.write_text(sg.render_config(template, share, run_dir / "data",
                                                       args.port))
                    entry = {"block": block, "shape": shape, "arm": name, "cells": []}
                    record["blocks"].append(entry)
                    service = sg.Service(runtime, config, run_dir, args.port, {})
                    try:
                        entry["ready_s"] = service.wait_ready()
                        for _ in range(2):  # both models active, their plans warm
                            short(args.port, "b", index)
                            short(args.port, "a", index + 1)
                            index += 2
                        for cell_name in arm.cells:
                            # B used last before A: A resident, B displaced where they
                            # do not fit together.
                            short(args.port, "b", index)
                            short(args.port, "a", index + 1)
                            index += 2
                            entry["cells"].append(run_cell(args.port, args.port + 1,
                                                           CELLS[cell_name], a_tokens, args))
                            cell = entry["cells"][-1]
                            print(json.dumps({"block": block, "shape": shape, "arm": name,
                                              **{k: v for k, v in cell.items()
                                                 if k not in ("requests", "client")}}),
                                  flush=True)
                    except Exception as e:  # recorded; the next server starts clean
                        entry["error"] = f"{type(e).__name__}: {e}"
                        print(json.dumps({"block": block, "shape": shape, "arm": name,
                                          "error": entry["error"]}), flush=True)
                    finally:
                        entry["stop"] = service.stop()
                        # The runtime's log (counts and times only, D-014) beside the record.
                        kept = out.parent / f"{out.stem}-b{block}-{shape}-{name}.log"
                        shutil.copyfile(run_dir / "runtime.log", kept)
                        entry["log"] = str(kept)
                        shutil.rmtree(run_dir, ignore_errors=True)
                    save()
    return 0


# -------------------------------------------------------------- summary

METRICS = ("b_ttft_s", "b_done_s", "a_added_s", "a_compute_s", "a_done_s", "wall_s",
           "wall_less_a_s", "paged_bytes", "swaps")


def collect(record: dict) -> dict[tuple, list[dict]]:
    """Each (shape, arm, cell)'s clean cells' metrics, in run order (computed again from
    the recorded breakdowns, so a record keeps every metric this version reports)."""
    rows: dict[tuple, list[dict]] = {}
    for entry in record["blocks"]:
        for cell in entry.get("cells", []):
            if not cell["problems"]:
                rows.setdefault((entry["shape"], entry["arm"], cell["cell"]), []).append(
                    cell_metrics(cell["requests"], cell.get("node_swaps")))
    return rows


def describe(values: list, scale: float = 1.0, digits: int = 2) -> str:
    if any(x is None for x in values):
        return "n/a"  # a record from before the swap spans were kept
    v = [x / scale for x in values]
    return f"{statistics.mean(v):.{digits}f} [{min(v):.{digits}f}, {max(v):.{digits}f}]"


def summary_lines(record: dict) -> list[str]:
    lines = ["| Shape | Arm | Cell | n | B TTFT s | B done s | A added s | A compute s | "
             "A done s | Wall s | Wall less A s | Node paged GiB | Swaps |",
             "| --- | --- | --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for (shape, arm, cell), cells in sorted(collect(record).items()):
        cols = [describe([c[m] for c in cells], 2**30 if m == "paged_bytes" else 1.0,
                         0 if m == "swaps" else 2) for m in METRICS]
        lines.append(f"| {shape} | {arm} | {cell} | {len(cells)} | " + " | ".join(cols) + " |")
    problems = [(e["block"], e["shape"], e["arm"], c["cell"], c["problems"])
                for e in record["blocks"] for c in e.get("cells", []) if c["problems"]]
    problems += [(e["block"], e["shape"], e["arm"], "-", [e["error"]])
                 for e in record["blocks"] if e.get("error")]
    for p in problems:
        lines.append(f"problem: block {p[0]} {p[1]} {p[2]} {p[3]}: {p[4][:2]}")
    return lines


def cmd_summary(args: argparse.Namespace) -> int:
    for name in args.files:
        record = json.loads(pathlib.Path(name).read_text())
        if record.get("format") != FORMAT:
            raise SystemExit(f"{name}: not a {FORMAT} record")
        print("\n".join(summary_lines(record)))
    return 0


def cmd_arms(_args: argparse.Namespace) -> int:
    for arm in ARMS.values():
        print(f"{arm.name}: client {arm.client or '{}'} a {arm.a_keys or '{}'} "
              f"cells {', '.join(arm.cells)}")
    for cell in CELLS.values():
        print(f"  {cell.name}: C{cell.c}, A {cell.a_class}, B {cell.b_class}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("arms")
    p = sub.add_parser("run")
    p.add_argument("--runtime", required=True)
    p.add_argument("--shape", action="append", required=True, metavar="NAME=A_ID,B_ID[,A_TOKENS]")
    p.add_argument("--out", required=True)
    p.add_argument("--label", default="s3")
    p.add_argument("--arms", default="rtc,ts,pa,guards")
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--a-tokens", type=int, default=1200)
    p.add_argument("--b-tokens", type=int, default=128)
    p.add_argument("--a-prompt-chars", type=int, default=800)
    p.add_argument("--b-prompt-chars", type=int, default=8000)
    p.add_argument("--arrival", type=float, default=2.0,
                   help="seconds after A's first tokens that B's requests are sent")
    p.add_argument("--settle", type=float, default=1.0,
                   help="seconds between the last response's end and the capture's stop")
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--slots", type=int, default=2)
    p.add_argument("--port", type=int, default=sg.PORT + 17)
    p.add_argument("--share", default="~/.local/share/llmp")
    s = sub.add_parser("summary")
    s.add_argument("files", nargs="+")
    args = ap.parse_args(argv)
    return {"arms": cmd_arms, "run": cmd_run, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
