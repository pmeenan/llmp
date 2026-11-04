#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""DSpark confidence calibration screen (README.md here): run and analysis.

    calibrate.py run --runtime RUNTIME --store STORE --out DIR [--port P]
                     [--draft-rows N] [--max-tokens N] [--sets greedy,agentic]
                     [--widths 1,4]
    calibrate.py analyze DIR... [--json OUT]
    calibrate.py costs DIR... [--json OUT]
    calibrate.py simulate --costs COSTS.json --baseline DIR... --candidate DIR... [--json OUT]
    calibrate.py ab GATE_OUT [--json OUT]

`run` starts one `llmp-runtime` serving DeepSeek V4 Flash 0731 with DSpark
(speculation on, every wave speculative, so C4 waves draft too) with the
diagnostic LLMP_DIAGNOSTIC_DRAFT_CALIBRATION set: for every judged verify the
runtime appends the drafter's per-row `conf_proj` confidences of the judged
rows and how many the target accepted (src/execution/confidence_budget.h,
DraftCalibrationRecord; no token or text). The client then sends each set's
prompts greedily over the chat route, C1 one at a time and C4 four together,
and records which lines of the log each cell produced. The sets are the
`--check greedy` prompts (docs/experiments/fast-swap/prompts.json: decode and
chat, eight) and the agentic transcripts (agentic_prompts.json here).

`analyze` reads runs' cells and reports, per cell and pooled, for the
reading the budget uses (row d's confidence c_d is the probability that draft
d is accepted given drafts 1..d-1 were; C_d = c_1 ... c_d that rows 1..d all
are): ten equal-width calibration buckets, ECE, mean |confidence - outcome|,
Brier score and per-depth means, for C_d against "rows 1..d accepted" over
every judged row (cumulative) and for c_d against "row d accepted" over the
rows reached (conditional), with the conditional AUROC. The verdict applies
the bound README.md fixed before the run (BOUND below).

`costs` reads runs' records for the verify-wave cost table: a wave's time is
the gap between its verdict and the previous wave's, kept only when both
waves hold the same slots (no prompt, plain wave or request between them),
and the table is each (width, draft rows a slot) cell's median gap.
`simulate` then replays recorded speculative waves under a confidence
budget (README.md, "Confidence-budgeted verification"): greedy acceptance
of a verify cut to k rows is min(accepted, k), exactly, so each policy's
committed tokens follow from the records, and its time from the table.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import pathlib
import signal
import socket
import subprocess
import sys
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
GREEDY_PROMPTS = ROOT / "docs/experiments/fast-swap/prompts.json"
AGENTIC_PROMPTS = HERE / "agentic_prompts.json"
V1_IDS = ROOT / "tests/unit/data/v1_frozen/v1-ids.json"

# Fixed in README.md ("The bound") before the first run; never changed after one.
BOUND = {
    "ece_max": 0.05,           # cumulative-reading ECE, every cell
    "depth_error_max": 0.05,   # |mean C_d - realised rate|, every depth with enough rows
    "depth_min_rows": 100,     # rows a depth needs before its error counts
    "auroc_min": 0.70,         # conditional discrimination, for the budget to be useful
}
BINS = 10


def published(name: str) -> str:
    data = json.loads(V1_IDS.read_text())
    for key, value in data["names"].items():
        if value == name:
            return data["artifacts"][key]
    raise SystemExit(f"{V1_IDS}: no published {name}")


# ---------------------------------------------------------------- run


def config_text(store: str, data: pathlib.Path, port: int, draft_rows: int | None,
                context: int, wave_form: str = "speculative") -> str:
    rows = f"draft_rows = {draft_rows}\n" if draft_rows else ""
    form = f'wave_form = "{wave_form}"\n' if wave_form != "auto" else ""
    return ("schema_version = 2\n[storage]\n"
            f'data_dir = "{data}"\ninstalled = "{store}"\n'
            f"[client]\nbind = [\"loopback\"]\nport = {port}\n"
            "[models.deepseek]\n"
            f'artifact = "{published("deepseek")}"\ndrafter = "{published("dspark")}"\n'
            "speculation = true\n" + form +
            f"context = {context}\nprefill_chunk = 4096\nmax_slots = 4\n" + rows)


def port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False


def wait_ready(proc: subprocess.Popen, port: int, timeout: float = 900) -> float:
    started = time.monotonic()
    while time.monotonic() - started < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"the runtime exited with {proc.returncode} before ready")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/v1/models")
            ok = conn.getresponse().status == 200
            conn.close()
            if ok:
                return time.monotonic() - started
        except OSError:
            pass
        time.sleep(0.5)
    raise RuntimeError("the runtime was not ready in time")


def chat(port: int, body: dict, barrier: threading.Barrier | None) -> dict:
    """One non-streamed greedy chat request: its usage, finish and client time."""
    record: dict = {"error": None}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
    try:
        conn.connect()
        if barrier is not None:
            barrier.wait(timeout=600)
        t0 = time.monotonic()
        conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        payload = response.read()
        record["seconds"] = time.monotonic() - t0
        if response.status != 200:
            record["error"] = f"HTTP {response.status}: {payload[:400]!r}"
            return record
        reply = json.loads(payload)
        record["usage"] = reply.get("usage")
        record["finish"] = reply["choices"][0].get("finish_reason")
    except Exception as e:  # recorded with the cell
        record["error"] = f"{type(e).__name__}: {e}"
        if barrier is not None:
            barrier.abort()
    finally:
        conn.close()
    return record


def load_sets() -> dict[str, list[dict]]:
    greedy = json.loads(GREEDY_PROMPTS.read_text())
    agentic = json.loads(AGENTIC_PROMPTS.read_text())
    return {
        "greedy": [{"id": p["id"], "messages": p["messages"]}
                   for p in greedy["decode"] + greedy["chat"]],
        "agentic": [{"id": p["id"], "messages": p["messages"], "tools": p["tools"]}
                    for p in agentic["prompts"]],
    }


def line_count(path: pathlib.Path) -> int:
    if not path.exists():
        return 0
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def cmd_run(args: argparse.Namespace) -> int:
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    os.chmod(out, 0o700)
    data = out / "data"
    calib = out / "calibration"
    data.mkdir(mode=0o700)
    calib.mkdir(mode=0o700)
    if port_open(args.port):
        raise SystemExit(f"something already listens on port {args.port}")
    config = out / "node.toml"
    config.write_text(config_text(args.store, data, args.port, args.draft_rows, args.context,
                                  args.wave_form))
    env = dict(os.environ, LLMP_DIAGNOSTIC_DRAFT_CALIBRATION=str(calib))
    for pair in args.env or []:
        name, _, value = pair.partition("=")
        env[name] = value
    log = open(out / "runtime.log", "wb")
    proc = subprocess.Popen([args.runtime, "--config", str(config), "--anchor",
                             str(out / "enrollment")], stdout=log, stderr=subprocess.STDOUT,
                            env=env)
    records = calib / "deepseek.draft-calibration.jsonl"
    run: dict = {"draft_rows": args.draft_rows, "max_tokens": args.max_tokens,
                 "env": args.env or [], "wave_form": args.wave_form,
                 "context": args.context, "records": records.name, "cells": []}
    sets = load_sets()
    try:
        run["ready_s"] = wait_ready(proc, args.port)
        if args.warmup:
            # Every width's shapes captured once before anything is measured.
            for width in (int(w) for w in args.widths.split(",")):
                group = sets["greedy"][:width]
                barrier = threading.Barrier(len(group)) if len(group) > 1 else None
                threads = [threading.Thread(target=chat, args=(args.port, {
                    "model": "deepseek", "messages": p["messages"], "max_tokens": 48,
                    "temperature": 0}, barrier)) for p in group]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
        for name in args.sets.split(","):
            prompts = sets[name]
            for width in (int(w) for w in args.widths.split(",")):
                first = line_count(records)
                t0 = time.monotonic()
                requests: list[dict] = []
                for g in range(0, len(prompts), width):
                    group = prompts[g:g + width]
                    barrier = threading.Barrier(len(group)) if len(group) > 1 else None
                    results: list[dict] = [{} for _ in group]

                    def one(i: int, p: dict) -> None:
                        body = {"model": "deepseek", "messages": p["messages"],
                                "max_tokens": args.max_tokens, "temperature": 0}
                        if "tools" in p:
                            body["tools"] = p["tools"]
                        results[i] = {"id": p["id"], **chat(args.port, body, barrier)}

                    threads = [threading.Thread(target=one, args=(i, p)) for i, p in enumerate(group)]
                    for t in threads:
                        t.start()
                    for t in threads:
                        t.join()
                    requests.extend(results)
                cell = {"set": name, "width": width, "first_line": first,
                        "end_line": line_count(records), "seconds": time.monotonic() - t0,
                        "requests": requests}
                run["cells"].append(cell)
                errors = [r["error"] for r in requests if r.get("error")]
                print(f"{name} C{width}: {cell['end_line'] - first} verifies, "
                      f"{sum((r.get('usage') or {}).get('completion_tokens', 0) for r in requests)} "
                      f"tokens, {len(errors)} errors {errors[:2]}", flush=True)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(180)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        run["returncode"] = proc.returncode
        log.close()
        text = (out / "runtime.log").read_text(errors="replace")
        marker = text.find(" draft_rows=")
        if marker >= 0:
            run["draft_rows_resolved"] = int(text[marker + 12:].split()[0])
        (out / "run.json").write_text(json.dumps(run, indent=1))
    failed = [r for c in run["cells"] for r in c["requests"] if r.get("error")]
    return 1 if failed or not run["cells"] else 0


# ---------------------------------------------------------------- analysis


def auroc(scores: list[float], labels: list[int]) -> float | None:
    """Mann-Whitney AUROC with ties counted half; None without both classes."""
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    rank_sum = 0.0
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            if labels[order[k]]:
                rank_sum += avg
        i = j + 1
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def calibration(pairs: list[tuple[float, int]]) -> dict:
    n = len(pairs)
    if n == 0:
        return {"rows": 0}
    buckets = [[0, 0.0, 0] for _ in range(BINS)]
    for p, y in pairs:
        b = buckets[min(int(p * BINS), BINS - 1)]
        b[0] += 1
        b[1] += p
        b[2] += y
    ece = sum(b[0] / n * abs(b[1] / b[0] - b[2] / b[0]) for b in buckets if b[0])
    return {
        "rows": n,
        "mean_confidence": sum(p for p, _ in pairs) / n,
        "realised": sum(y for _, y in pairs) / n,
        "ece": ece,
        "mean_abs_error": sum(abs(p - y) for p, y in pairs) / n,
        "brier": sum((p - y) ** 2 for p, y in pairs) / n,
        "auroc": auroc([p for p, _ in pairs], [y for _, y in pairs]),
        "buckets": [{"range": [k / BINS, (k + 1) / BINS], "rows": b[0],
                     "mean_confidence": b[1] / b[0] if b[0] else None,
                     "realised": b[2] / b[0] if b[0] else None}
                    for k, b in enumerate(buckets)],
    }


def analyze_records(records: list[dict]) -> dict:
    cumulative: list[tuple[float, int]] = []
    conditional: list[tuple[float, int]] = []
    by_depth: dict[int, dict] = {}
    verifies = 0
    for r in records:
        if r.get("sampled"):
            continue
        confs = r["c"]
        if any(c is None for c in confs):
            continue
        verifies += 1
        accepted = r["accepted"]
        cum = 1.0
        for d, c in enumerate(confs, start=1):
            cum *= c
            y = 1 if accepted >= d else 0
            cumulative.append((cum, y))
            stat = by_depth.setdefault(d, {"rows": 0, "sum_cum": 0.0, "sum_y": 0,
                                           "reached": 0, "sum_c": 0.0, "sum_y_reached": 0})
            stat["rows"] += 1
            stat["sum_cum"] += cum
            stat["sum_y"] += y
            if accepted >= d - 1:  # drafts 1..d-1 accepted: row d was reached
                conditional.append((c, y))
                stat["reached"] += 1
                stat["sum_c"] += c
                stat["sum_y_reached"] += y
    depths = []
    for d in sorted(by_depth):
        s = by_depth[d]
        depths.append({
            "depth": d, "rows": s["rows"],
            "mean_cumulative_confidence": s["sum_cum"] / s["rows"],
            "realised_cumulative": s["sum_y"] / s["rows"],
            "reached": s["reached"],
            "mean_conditional_confidence": s["sum_c"] / s["reached"] if s["reached"] else None,
            "realised_conditional": s["sum_y_reached"] / s["reached"] if s["reached"] else None,
        })
    return {"verifies": verifies, "cumulative": calibration(cumulative),
            "conditional": calibration(conditional), "depths": depths}


def verdict(cell: dict) -> dict:
    cum = cell["cumulative"]
    reasons = []
    if cum.get("rows", 0) == 0:
        return {"calibrated": False, "useful": False, "reasons": ["no rows"]}
    if cum["ece"] > BOUND["ece_max"]:
        reasons.append(f"cumulative ECE {cum['ece']:.4f} > {BOUND['ece_max']}")
    for d in cell["depths"]:
        if d["rows"] >= BOUND["depth_min_rows"]:
            err = abs(d["mean_cumulative_confidence"] - d["realised_cumulative"])
            if err > BOUND["depth_error_max"]:
                reasons.append(f"depth {d['depth']} |C-a| {err:.4f} > {BOUND['depth_error_max']}")
    roc = cell["conditional"].get("auroc")
    useful = roc is not None and roc >= BOUND["auroc_min"]
    if not useful:
        reasons.append(f"conditional AUROC {roc} < {BOUND['auroc_min']}")
    return {"calibrated": not [r for r in reasons if "AUROC" not in r], "useful": useful,
            "reasons": reasons}


def read_jsonl(path: pathlib.Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def cmd_analyze(args: argparse.Namespace) -> int:
    cells: dict[str, list[dict]] = {}
    sources = []
    for d in args.dirs:
        run_dir = pathlib.Path(d)
        run = json.loads((run_dir / "run.json").read_text())
        lines = read_jsonl(run_dir / "calibration" / run["records"])
        sources.append({"dir": run_dir.name, "draft_rows": run["draft_rows"],
                        "max_tokens": run["max_tokens"], "records": len(lines)})
        for c in run["cells"]:
            key = f"{c['set']} C{c['width']}" + (f" rows{run['draft_rows']}"
                                                 if run["draft_rows"] else "")
            part = lines[c["first_line"]:c["end_line"]]
            for r in part:
                if r["width"] > c["width"]:
                    raise SystemExit(f"{key}: a record of a wider wave ({r['width']})")
            cells.setdefault(key, []).extend(part)
    report = {"bound": BOUND, "sources": sources, "cells": {}}
    pooled: list[dict] = []
    for key, records in cells.items():
        result = analyze_records(records)
        result["verdict"] = verdict(result)
        report["cells"][key] = result
        pooled.extend(records)
    report["pooled"] = analyze_records(pooled)
    report["pooled"]["verdict"] = verdict(report["pooled"])
    # The bound's cells: each set at C1 and C4 at the default depth; others
    # (C2, a deeper --draft-rows) are reported beside them.
    bound = [c for key, c in report["cells"].items()
             if key.split()[1] in ("C1", "C4") and "rows" not in key]
    report["bound_cells"] = [key for key in report["cells"]
                             if key.split()[1] in ("C1", "C4") and "rows" not in key]
    report["calibrated"] = bool(bound) and all(c["verdict"]["calibrated"] for c in bound)
    report["useful"] = bool(bound) and all(c["verdict"]["useful"] for c in bound)
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(report, indent=1) + "\n")
    for key, c in list(report["cells"].items()) + [("pooled", report["pooled"])]:
        cum, cond = c["cumulative"], c["conditional"]
        print(f"## {key}: {c['verifies']} verifies, {cum.get('rows', 0)} rows")
        if not cum.get("rows"):
            continue
        print(f"cumulative: ECE {cum['ece']:.4f}, mean|C-a| {cum['mean_abs_error']:.4f}, "
              f"Brier {cum['brier']:.4f}, mean C {cum['mean_confidence']:.4f} vs "
              f"{cum['realised']:.4f}, AUROC {cum['auroc']}")
        print(f"conditional: ECE {cond['ece']:.4f}, mean|c-a| {cond['mean_abs_error']:.4f}, "
              f"mean c {cond['mean_confidence']:.4f} vs {cond['realised']:.4f}, "
              f"AUROC {cond['auroc']}")
        for d in c["depths"]:
            mc = d["mean_conditional_confidence"]
            rc = d["realised_conditional"]
            print(f"  depth {d['depth']}: rows {d['rows']}, C {d['mean_cumulative_confidence']:.3f} "
                  f"vs {d['realised_cumulative']:.3f}; reached {d['reached']}, c "
                  f"{mc if mc is None else round(mc, 3)} vs {rc if rc is None else round(rc, 3)}")
        print("  buckets (cumulative):", ", ".join(
            f"[{b['range'][0]:.1f},{b['range'][1]:.1f}) {b['rows']}: "
            f"{b['mean_confidence']:.3f}/{b['realised']:.3f}" for b in cum["buckets"] if b["rows"]))
        print("  verdict:", c["verdict"])
    print("calibrated:", report["calibrated"], "useful:", report["useful"])
    return 0


# ---------------------------------------------------------------- costs


def cell_records(run_dir: pathlib.Path) -> list[tuple[dict, list[dict]]]:
    run = json.loads((run_dir / "run.json").read_text())
    lines = read_jsonl(run_dir / "calibration" / run["records"])
    return [(c, lines[c["first_line"]:c["end_line"]]) for c in run["cells"]]


def waves(records: list[dict]) -> list[dict]:
    """Records grouped by wave serial, in order."""
    by: dict[int, dict] = {}
    for r in records:
        w = by.setdefault(r["wave"], {"wave": r["wave"], "width": r["width"], "us": 0,
                                       "slots": [], "rows": [], "accepted": [], "c": []})
        w["us"] = max(w["us"], r["us"])
        w["slots"].append(r["slot"])
        w["rows"].append(len(r["c"]))
        w["accepted"].append(r["accepted"])
        w["c"].append(r["c"])
    return [by[k] for k in sorted(by)]


def median(values: list[float]) -> float:
    v = sorted(values)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


MIN_WAVES = 10  # waves a cost point needs


def cmd_costs(args: argparse.Namespace) -> int:
    gaps: dict[tuple[int, int], list[float]] = {}
    for d in args.dirs:
        for _, records in cell_records(pathlib.Path(d)):
            ws = waves(records)
            for prev, w in zip(ws, ws[1:]):
                # Consecutive waves of the same slots: nothing ran between them.
                if (w["wave"] != prev["wave"] + 1 or sorted(w["slots"]) != sorted(prev["slots"])
                        or len(w["slots"]) != w["width"]):
                    continue
                gaps.setdefault((w["width"], sum(w["rows"])), []).append(
                    (w["us"] - prev["us"]) / 1000.0)
    table = {f"{w}x{r}": {"width": w, "rows_total": r, "waves": len(g), "median_ms": median(g)}
             for (w, r), g in sorted(gaps.items()) if len(g) >= MIN_WAVES}
    for t in table.values():
        print(f"width {t['width']} rows {t['rows_total']}: {t['waves']} waves, "
              f"median {t['median_ms']:.2f} ms")
    widths = sorted({t["width"] for t in table.values()})
    env = ";".join(f"{w}:" + ",".join(f"{t['rows_total']}={t['median_ms']:.2f}"
                                       for t in table.values() if t["width"] == w)
                   for w in widths)
    print(f"LLMP_DIAGNOSTIC_CONFIDENCE_BUDGET={env}")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps({"table": table, "env": env}, indent=1) + "\n")
    return 0


def wave_ms(table: dict, width: int, total_drafts: int) -> float:
    """A wave's time for `total_drafts` draft rows over `width` slots: linear in
    total rows between the table's points, the first's below them, never
    extrapolated (execution::BudgetCostsByTotalRows)."""
    points = sorted((t["rows_total"], t["median_ms"]) for t in table["table"].values()
                    if t["width"] == width)
    if not points:
        raise SystemExit(f"no cost for width {width}")
    if total_drafts <= points[0][0]:
        return points[0][1]
    for (r0, t0), (r1, t1) in zip(points, points[1:]):
        if total_drafts <= r1:
            return t0 + (t1 - t0) * (total_drafts - r0) / (r1 - r0)
    return points[-1][1]


def budget(confs: list[list[float]], width: int, table: dict) -> list[int]:
    """execution::ChooseWaveConfidenceBudgets on the table: rows in descending
    cumulative confidence across slots (each slot a prefix), keeping the row
    count with the most expected tokens per ms (ties: fewer rows)."""
    cum = []
    for c in confs:
        p, row = 1.0, []
        for x in c:
            p *= x
            row.append(p)
        cum.append(row)
    most = max(t["rows_total"] for t in table["table"].values() if t["width"] == width)
    nxt = [0] * len(confs)
    order = []
    while len(order) < most:
        pick = None
        for s in range(len(confs)):
            if nxt[s] < len(cum[s]) and (pick is None or cum[s][nxt[s]] > cum[pick][nxt[pick]]):
                pick = s
        if pick is None:
            break
        order.append(pick)
        nxt[pick] += 1
    tokens = float(len(confs))
    best, best_rows = tokens / wave_ms(table, width, 0), 0
    nxt = [0] * len(confs)
    for r, s in enumerate(order, start=1):
        tokens += cum[s][nxt[s]]
        nxt[s] += 1
        u = tokens / wave_ms(table, width, r)
        if u > best:
            best, best_rows = u, r
    k = [0] * len(confs)
    for s in order[:best_rows]:
        k[s] += 1
    return k


def uniform_budget(confs: list[list[float]], width: int, table: dict) -> list[int]:
    """One depth for every slot of the wave (so a width's verify shapes stay its
    depths): the k with the most expected tokens per ms."""
    most = max(t["rows_total"] for t in table["table"].values() if t["width"] == width)
    depth = min(len(c) for c in confs)
    best, best_k = len(confs) / wave_ms(table, width, 0), 0
    for k in range(1, depth + 1):
        if k * width > most:
            break
        tokens = len(confs)
        for c in confs:
            p = 1.0
            for x in c[:k]:
                p *= x
                tokens += p
        u = tokens / wave_ms(table, width, k * width)
        if u > best:
            best, best_k = u, k
    return [best_k] * len(confs)


def replay(dirs: list[str], table: dict, policy: str) -> dict:
    out: dict[str, dict] = {}
    for d in dirs:
        for cell, records in cell_records(pathlib.Path(d)):
            key = f"{cell['set']} C{cell['width']}"
            acc = out.setdefault(key, {"waves": 0, "tokens": 0.0, "ms": 0.0, "rows": 0})
            for w in waves(records):
                if policy == "full":
                    k = w["rows"]
                elif policy == "uniform":
                    k = uniform_budget(w["c"], w["width"], table)
                else:
                    k = budget(w["c"], w["width"], table)
                acc["waves"] += 1
                acc["tokens"] += sum(1 + min(a, kk) for a, kk in zip(w["accepted"], k))
                acc["rows"] += sum(k)
                acc["ms"] += wave_ms(table, w["width"], sum(k))
    for acc in out.values():
        acc["tok_s"] = acc["tokens"] / acc["ms"] * 1000.0
    return out


def cmd_simulate(args: argparse.Namespace) -> int:
    table = json.loads(pathlib.Path(args.costs).read_text())
    base = replay(args.baseline, table, "full")
    cand = replay(args.candidate, table, "budget")
    full = replay(args.candidate, table, "full")
    uniform = replay(args.candidate, table, "uniform")
    report = {"baseline": base, "candidate_full": full, "candidate_budget": cand,
              "candidate_uniform": uniform}
    for key in base:
        b, c, f = base[key], cand.get(key), full.get(key)
        if c is None:
            continue
        print(f"{key}: baseline {b['tok_s']:.2f} tok/s ({b['tokens'] / b['waves']:.2f} a wave); "
              f"deeper full {f['tok_s']:.2f}; budgeted {c['tok_s']:.2f} "
              f"({c['rows'] / c['waves']:.2f} draft rows a wave), "
              f"{(c['tok_s'] / b['tok_s'] - 1) * 100:+.1f}%; one depth a wave "
              f"{uniform[key]['tok_s']:.2f}, {(uniform[key]['tok_s'] / b['tok_s'] - 1) * 100:+.1f}%")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(report, indent=1) + "\n")
    return 0


# ---------------------------------------------------------------- the A/B


AB_METRICS = ("C1.decode_tok_s", "C2.decode_tok_s", "C4.decode_tok_s",
              "C1.wall_tok_s", "C2.wall_tok_s", "C4.wall_tok_s")


def cmd_ab(args: argparse.Namespace) -> int:
    """tools/speed_gate.py run records (old: the default, new: the budget) by block:
    each arm's mean, the new/old ratio of block means, and the noise, the larger of
    each block's two same-arm runs' relative difference (README.md's rule)."""
    runs = sorted((pathlib.Path(args.out) / "runs").glob("*.json"))
    blocks: dict[int, dict[str, list[dict]]] = {}
    for path in runs:
        r = json.loads(path.read_text())
        if r.get("error") or r.get("problems"):
            raise SystemExit(f"{path.name}: {r.get('error') or r.get('problems')}")
        blocks.setdefault(r["block"], {}).setdefault(r["label"], []).append(r["metrics"])
    report: dict = {"blocks": sorted(blocks), "metrics": {}}
    for m in AB_METRICS:
        old = [x[m] for b in blocks.values() for x in b.get("old", []) if m in x]
        new = [x[m] for b in blocks.values() for x in b.get("new", []) if m in x]
        if not old or not new:
            continue
        noise = 0.0
        for b in blocks.values():
            for arm in ("old", "new"):
                v = [x[m] for x in b.get(arm, []) if m in x]
                if len(v) == 2:
                    noise = max(noise, abs(v[0] - v[1]) / min(v))
        ratio = (sum(new) / len(new)) / (sum(old) / len(old))
        report["metrics"][m] = {"old": old, "new": new, "ratio": ratio, "noise": noise}
        print(f"{m}: old {sum(old) / len(old):.2f}, new {sum(new) / len(new):.2f}, "
              f"new/old {ratio:.4f}, noise {noise:.4f}")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(report, indent=1) + "\n")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--runtime", required=True)
    run.add_argument("--store", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--port", type=int, default=18431)
    run.add_argument("--draft-rows", type=int, default=None)
    run.add_argument("--max-tokens", type=int, default=256)
    run.add_argument("--context", type=int, default=32768)
    run.add_argument("--sets", default="greedy,agentic")
    run.add_argument("--widths", default="1,4")
    run.add_argument("--warmup", action="store_true")
    run.add_argument("--wave-form", default="speculative", choices=["speculative", "plain", "auto"])
    run.add_argument("--env", action="append", metavar="NAME=VALUE",
                     help="a runtime diagnostic, e.g. LLMP_DIAGNOSTIC_CONFIDENCE_BUDGET=...")
    costs = sub.add_parser("costs")
    costs.add_argument("dirs", nargs="+")
    costs.add_argument("--json")
    sim = sub.add_parser("simulate")
    sim.add_argument("--costs", required=True)
    sim.add_argument("--baseline", nargs="+", required=True)
    sim.add_argument("--candidate", nargs="+", required=True)
    sim.add_argument("--json")
    ab = sub.add_parser("ab")
    ab.add_argument("out")
    ab.add_argument("--json")
    analyze = sub.add_parser("analyze")
    analyze.add_argument("dirs", nargs="+")
    analyze.add_argument("--json")
    args = parser.parse_args()
    return {"run": cmd_run, "analyze": cmd_analyze, "costs": cmd_costs,
            "simulate": cmd_simulate, "ab": cmd_ab}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
