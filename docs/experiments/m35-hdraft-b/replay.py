#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""HDraft-b's transcript replay: one run of one arm (README.md here).

    replay.py --family F --runtime RT --label old|new --run N --conv CONV.jsonl
              --context TOKENS --out DIR [--share DIR] [--port P] [--env K=V ...]
              [--widths 1,2,4] [--passes 2] [--max-tokens 256] [--chars-per-token 2.6]

Serves speed_gate.py's family F (its v1 import and table) with `context`
raised to TOKENS and enough slots for the widest cell, then replays agent
request sequences (docs/experiments/m35-hdraft/extract_transcripts.py's
output) over the chat route: each prompt is a sequence's messages up to an
assistant turn, cut so it fits the context, flattened to plain roles
(system, user, assistant; tool results become user turns, tool calls JSON
text). One warm-up request, then PASSES passes of cells C1, C2, C4..., each
with distinct prompts, the same in every run; greedy and streamed, measured
as speed_gate.py measures a cell (prefill_s, decode_tok_s, wall_tok_s).

Writes DIR/<F>-<label>-r<N>.json: per request only counts, timings and the
reply's SHA-256 (never prompt or reply text, AGENTS.md rule 8), and the
runtime's final speculation counters. The transcripts stay on the hosts,
mode 0600.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys
import threading

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "tools"))
import speed_gate as sg  # noqa: E402


def flatten(messages):
    out = []
    for m in messages:
        role = m.get("role")
        text = m.get("content") or ""
        if role == "tool":
            role, text = "user", "Tool result:\n" + text
        elif role == "assistant" and m.get("tool_calls"):
            text = (text + "\n" if text else "") + json.dumps(m["tool_calls"])
        if role not in ("system", "user", "assistant"):
            continue
        if role == "system" and out:
            role = "user"
        if out and out[-1]["role"] == role:
            out[-1]["content"] += "\n\n" + text
        else:
            out.append({"role": role, "content": text})
    return out


def prompts(conv, budget_chars, count):
    """`count` prompts: from sequences in a fixed order (by the SHA-256 of their
    IDs), the longest prefix ending before an assistant turn that fits."""
    seqs = []
    with open(conv) as f:
        for line in f:
            d = json.loads(line)
            seqs.append((hashlib.sha256(d["id"].encode()).hexdigest(), d["messages"]))
    seqs.sort(key=lambda s: s[0])
    chosen = []
    for _, messages in seqs:
        flat = flatten(messages)
        size = 0
        cut = None
        for i, m in enumerate(flat):
            if m["role"] == "assistant" and i > 0 and flat[i - 1]["role"] == "user":
                if size >= budget_chars // 2:
                    cut = i
            size += len(m["content"]) + 16
            if size > budget_chars:
                break
        if cut is not None:
            chosen.append(flat[:cut])
        if len(chosen) == count:
            return chosen
    raise SystemExit(f"only {len(chosen)} sequences give a prompt of the size asked")


def cell(port, model, max_tokens, batch):
    barrier = threading.Barrier(len(batch))
    results = [None] * len(batch)

    def one(i):
        body = {"model": model, "stream": True, "stream_options": {"include_usage": True},
                "temperature": 0, "max_tokens": max_tokens, "messages": batch[i]}
        results[i] = sg.stream_chat(port, body, barrier)

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(batch))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # A reply of no text (the model's first token ends the turn: Gemma 4 on some
    # agent prompts) has no first chunk: it is recorded as `empty` and left out
    # of the cell's metrics, the same in both arms (greedy, same prompts).
    for r in results:
        if (r["error"] == "the stream ended without t_first" and "t_end" in r
                and (r.get("usage") or {}).get("completion_tokens", 2) <= 1):
            r["empty"] = True
            r["error"] = None
    live = [r for r in results if not r.get("empty")]
    out = {"width": len(batch), "empty": len(results) - len(live), "requests": [
        {k: r.get(k) for k in ("error", "finish", "reply_sha256", "usage", "empty")}
        for r in results]}
    if live and not any(r["error"] for r in live):
        out["metrics"] = sg.cell_metrics(live)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--runtime", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--conv", required=True)
    ap.add_argument("--context", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--share", default="~/.local/share/llmp")
    ap.add_argument("--port", type=int, default=sg.PORT)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--widths", default="1,2,4")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--chars-per-token", type=float, default=2.6)
    a = ap.parse_args()
    family = sg.FAMILIES[a.family]
    widths = [int(w) for w in a.widths.split(",")]
    template = sg.config_template(family, a.label)
    template, n = re.subn(r"(?m)^context = \d+$", f"context = {a.context}", template)
    if n != 1:
        raise SystemExit("the family's table has no single context line")
    template = re.sub(r"(?m)^max_slots = (\d+)$",
                      lambda m: f"max_slots = {max(int(m.group(1)), max(widths))}", template)
    budget = int((a.context - a.max_tokens - 512) * a.chars_per_token)
    batches_needed = 1 + a.passes * sum(widths)
    chosen = prompts(a.conv, budget, batches_needed)

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    run_dir = sg.fresh_run_dir(out, f"{a.family}-{a.label}-r{a.run}")
    config = run_dir / "node.toml"
    share = pathlib.Path(a.share).expanduser().resolve()
    config.write_text(sg.render_config(template, share, run_dir / "data", a.port))
    env = dict(kv.partition("=")[::2] for kv in a.env)
    record = {"family": a.family, "label": a.label, "run": a.run, "context": a.context,
              "max_tokens": a.max_tokens, "widths": widths, "passes": a.passes,
              "runtime": a.runtime, "host": sg.host_facts(), "env": env}
    service = sg.Service(pathlib.Path(a.runtime), config, run_dir, a.port, env)
    try:
        record["ready_s"] = service.wait_ready()
        index = 0
        record["warmup"] = cell(a.port, family.model, a.max_tokens, chosen[index:index + 1])
        index += 1
        record["passes_data"] = []
        for _ in range(a.passes):
            cells = {}
            for w in widths:
                cells[f"C{w}"] = cell(a.port, family.model, a.max_tokens, chosen[index:index + w])
                index += w
            record["passes_data"].append(cells)
    finally:
        record["stop"] = service.stop()
    marker = f"serving final {family.model}:"
    for line in (run_dir / "runtime.log").read_text(errors="replace").splitlines():
        if marker in line:
            try:
                record["final_stats"] = json.loads(line.split(marker, 1)[1])
            except ValueError:
                pass
    metrics = {}
    for w in widths:
        vals = [p[f"C{w}"].get("metrics", {}) for p in record["passes_data"]]
        for k in ("prefill_s", "decode_tok_s", "wall_tok_s"):
            got = [v[k] for v in vals if k in v]
            if got:
                metrics[f"C{w}.{k}"] = sum(got) / len(got)
    record["metrics"] = metrics
    record["errors"] = [r["error"] for p in record["passes_data"] for c in p.values()
                        for r in c["requests"] if r["error"]]
    path = out / f"{a.family}-{a.label}-r{a.run}.json"
    path.write_text(json.dumps(record, indent=1))
    os.chmod(path, 0o600)
    shutil.rmtree(run_dir / "data", ignore_errors=True)  # spill and state
    print(json.dumps({"metrics": metrics, "errors": record["errors"][:3]}))
    return 1 if record["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
