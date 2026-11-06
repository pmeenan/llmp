#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""History-copy drafts: capture and decode benchmark (README.md here).

    run.py --runtime RT --store STORE --out DIR --target ID [--drafter ID]
           [--template chatml|gemma] [--env K=V ...] [--no-speculation]
           capture [--max-tokens N] [--limit N]
    run.py ... bench [--max-tokens N] [--widths 1,2,4] [--subset N] [--repeats R]

`capture` serves one model greedily (C1) and sends every corpus prompt, rendered
with the model's chat template, to the literal completions route with
echo + logprobs + return_tokens_as_token_ids, and writes DIR/transcripts.txt
(`category prompt_tokens id id ...`, the format llmp_history_copy_replay reads).
`bench` sends a stratified subset at C1/C2/C4 (streamed; decode rate is
completion tokens after the first over the time from the first chunk to the
last) and writes DIR/bench.json with per-request records and the runtime's
speculation counters. Raw output stays outside the repository.
"""
import argparse
import http.client
import json
import os
import pathlib
import shutil
import signal
import socket
import subprocess
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent
CORPUS = HERE / "corpus.json"
TOOLS = [{"type": "function", "function": {"name": n, "description": d, "parameters": {
    "type": "object", "properties": {k: {"type": "string"} for k in props}, "required": list(props)}}}
    for n, d, props in (("read_file", "Read a file", ["path"]),
                        ("grep", "Search a file for a pattern", ["pattern", "path"]),
                        ("run_tests", "Run the unit tests", ["filter"]))]


def render(messages, template):
    out = []
    if template == "gemma":
        system = "".join(m["content"] + "\n\n" for m in messages if m["role"] == "system")
        out.append("<bos>")
        for m in messages:
            role = m["role"]
            if role == "system":
                continue
            if role == "assistant":
                calls = m.get("tool_calls") or []
                body = (m["content"] or "") + "".join(
                    f"\n[tool call] {c['function']['name']} {c['function']['arguments']}" for c in calls)
                out.append(f"<start_of_turn>model\n{body}<end_of_turn>\n")
            else:
                text = m["content"] if role == "user" else f"[tool result]\n{m['content']}"
                out.append(f"<start_of_turn>user\n{system}{text}<end_of_turn>\n")
                system = ""
        out.append("<start_of_turn>model\n")
        return "".join(out)
    if template == "llama3":
        flat = flatten(messages)
        system = ""
        out.append("<|begin_of_text|>")
        first = True
        for m in flat:
            text = (system + m["content"]) if first and m["role"] == "user" else m["content"]
            first = False
            out.append(f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{text}<|eot_id|>")
        out.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return "".join(out)
    for m in messages:
        role = m["role"]
        if role == "assistant":
            calls = m.get("tool_calls") or []
            body = (m["content"] or "") + "".join(
                f"\n<tool_call>\n{json.dumps({'name': c['function']['name'], 'arguments': json.loads(c['function']['arguments'])})}\n</tool_call>"
                for c in calls)
            out.append(f"<|im_start|>assistant\n{body}<|im_end|>\n")
        elif role == "tool":
            out.append(f"<|im_start|>user\n<tool_response>\n{m['content']}\n</tool_response><|im_end|>\n")
        else:
            out.append(f"<|im_start|>{role}\n{m['content']}<|im_end|>\n")
    out.append("<|im_start|>assistant\n" + ("" if template == "chatml2" else "<think>\n\n</think>\n\n"))
    return "".join(out)


def flatten(messages):
    """Tool turns as plain text, for templates without a verified tool-call format."""
    out = []
    for m in messages:
        if m["role"] == "assistant" and m.get("tool_calls"):
            calls = "".join(f"[tool call] {c['function']['name']} {c['function']['arguments']}\n"
                            for c in m["tool_calls"])
            out.append({"role": "assistant", "content": (m["content"] or "") + calls})
        elif m["role"] == "tool":
            out.append({"role": "user", "content": "[tool result]\n" + m["content"]})
        else:
            out.append(m)
    # Templates that require alternating roles: the system prompt joins the
    # first user turn and adjacent turns of one role are one turn.
    merged = []
    system = "".join(m["content"] + "\n\n" for m in out if m["role"] == "system")
    for m in out:
        if m["role"] == "system":
            continue
        content = (system + m["content"]) if not merged and m["role"] == "user" else m["content"]
        if merged and merged[-1]["role"] == m["role"]:
            merged[-1]["content"] += "\n\n" + content
        else:
            merged.append({"role": m["role"], "content": content})
    return merged


def port_open(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False


def wait_ready(proc, port, timeout=900):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"runtime exited {proc.returncode} before ready")
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            c.request("GET", "/v1/models")
            ok = c.getresponse().status == 200
            c.close()
            if ok:
                return time.monotonic() - t0
        except OSError:
            pass
        time.sleep(0.5)
    raise RuntimeError("runtime not ready in time")


def post(port, body, barrier=None, route="/v1/completions"):
    rec = {"error": None}
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
    try:
        c.connect()
        if barrier is not None:
            barrier.wait(timeout=900)
        t0 = time.monotonic()
        c.request("POST", route, json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            rec["error"] = f"HTTP {r.status}: {r.read()[:300]!r}"
            return rec
        if body.get("stream"):
            first = last = None
            usage = None
            text = []
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                ev = json.loads(line[5:])
                now = time.monotonic()
                if ev.get("usage"):
                    usage = ev["usage"]
                delta = (ev["choices"][0].get("delta") or {}) if ev.get("choices") else {}
                piece = (delta.get("content") or "") + (delta.get("reasoning") or "")
                if piece or delta.get("tool_calls"):
                    first = first or now
                    last = now
                    text.append(piece + (json.dumps(delta["tool_calls"])
                                         if delta.get("tool_calls") else ""))
            rec.update(usage=usage, text="".join(text), first=None if first is None else first - t0,
                       decode_seconds=None if first is None else last - first,
                       seconds=time.monotonic() - t0)
        else:
            rec.update(reply=json.loads(r.read()), seconds=time.monotonic() - t0)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        if barrier is not None:
            barrier.abort()
    finally:
        c.close()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runtime", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--drafter")
    ap.add_argument("--template", default="chatml")
    ap.add_argument("--port", type=int, default=18431)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--no-tools", action="store_true")
    ap.add_argument("--salt", action="store_true", help="bench: a nonce opens every request, so no prefix is cached")
    ap.add_argument("--no-speculation", action="store_true")
    ap.add_argument("--extra", action="append", default=[], help="extra [models.m] TOML lines")
    ap.add_argument("--keep-data", action="store_true",
                    help="keep the runtime's data directory (its state and spill files) after the run")
    ap.add_argument("mode", choices=["capture", "bench", "logprobs"])
    ap.add_argument("--max-tokens", type=int, default=320)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--capture-threads", type=int, default=4)
    ap.add_argument("--top", type=int, default=0, help="capture: top-k logprobs per generated token")
    ap.add_argument("--prompt-ids", help="capture: prompts as token IDs, lines `ID N t1 .. tN` "
                    "(history_quality.py); transcripts.txt then holds `ID N_PROMPT ids..`")
    ap.add_argument("--widths", default="1,2,4")
    ap.add_argument("--subset", type=int, default=12)
    ap.add_argument("--repeats", type=int, default=1)
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = out / "data"
    data.mkdir(mode=0o700, exist_ok=True)
    cfg = ["schema_version = 2", "[storage]", f'data_dir = "{data}"', f'installed = "{a.store}"',
           "[client]", 'bind = ["loopback"]', f"port = {a.port}", "[models.m]",
           f'artifact = "{a.target}"']
    if a.drafter:
        cfg.append(f'drafter = "{a.drafter}"')
    if a.no_speculation:
        cfg.append("speculation = false")
    cfg += [f"context = {a.context}", "prefill_chunk = 2048", f"max_slots = {a.slots}"] + a.extra
    (out / "node.toml").write_text("\n".join(cfg) + "\n")
    env = dict(os.environ)
    for kv in a.env:
        k, _, v = kv.partition("=")
        env[k] = v
    if port_open(a.port):
        raise SystemExit("port in use")
    log = open(out / "runtime.log", "ab")
    proc = subprocess.Popen([a.runtime, "--config", str(out / "node.toml"), "--anchor",
                             str(out / "enrollment")], stdout=log, stderr=subprocess.STDOUT, env=env)
    prompts = json.loads(CORPUS.read_text())["prompts"]

    def chat_body(messages):
        if a.salt:
            messages = [dict(m) for m in messages]
            first = next(m for m in messages if m["role"] == "user")
            first["content"] = f"[request {os.urandom(8).hex()}]\n" + first["content"]
        if a.no_tools:
            return {"messages": flatten(messages)}
        return {"messages": messages, "tools": TOOLS}
    result = {"args": vars(a)}
    try:
        result["ready_s"] = wait_ready(proc, a.port)
        base = {"model": "m", "temperature": 0, "add_special_tokens": a.template != "gemma"}
        if a.mode == "capture":
            sel = prompts[:a.limit] if a.limit else prompts
            if a.prompt_ids:
                sel = []
                for line in pathlib.Path(a.prompt_ids).read_text().splitlines():
                    f = line.split()
                    ids = [int(t) for t in f[2:]]
                    assert len(ids) == int(f[1]), line[:80]
                    sel.append({"id": f[0], "category": f[0], "ids": ids})
            lines, errors, tops = [None] * len(sel), [], []
            queue = list(enumerate(sel))
            lock = threading.Lock()

            def worker():
                while True:
                    with lock:
                        if not queue:
                            return
                        i, p = queue.pop(0)
                    prompt = p["ids"] if "ids" in p else render(p["messages"], a.template)
                    body = dict(base, prompt=prompt,
                                max_tokens=a.max_tokens, echo=True, logprobs=a.top,
                                return_tokens_as_token_ids=True)
                    r = post(a.port, body)
                    if r["error"]:
                        errors.append((p["id"], r["error"]))
                        continue
                    ch = r["reply"]["choices"][0]
                    toks = [int(t.split(":")[1]) for t in ch["logprobs"]["tokens"]]
                    n_prompt = r["reply"]["usage"]["prompt_tokens"]
                    if "ids" in p and toks[:n_prompt] != p["ids"]:
                        errors.append((p["id"], "the echoed prompt differs from the sent IDs"))
                        continue
                    lines[i] = f"{p['category']} {n_prompt} " + " ".join(map(str, toks))
                    if a.top:
                        lp = ch["logprobs"]
                        tops.append({"id": p["id"], "n_prompt": n_prompt, "tokens": toks[n_prompt:],
                                     "token_logprobs": lp["token_logprobs"][n_prompt:],
                                     "top": [{k.split(":")[1] if k.startswith("token_id:") else k: v
                                              for k, v in t.items()} if t else {}
                                             for t in lp["top_logprobs"][n_prompt:]]})
                    print(p["id"], n_prompt, len(toks) - n_prompt, ch.get("finish_reason"),
                          flush=True)

            ts = [threading.Thread(target=worker) for _ in range(a.capture_threads)]
            [t.start() for t in ts]
            [t.join() for t in ts]
            lines = [l for l in lines if l]
            (out / "transcripts.txt").write_text("\n".join(lines) + "\n")
            result["errors"] = errors
            if a.top:
                (out / "tops.json").write_text(json.dumps(tops))
        elif a.mode == "logprobs":
            # The subset's prompts one at a time with each token's top alternatives,
            # for the margin at a point where two arms' greedy texts part.
            cats = sorted({p["category"] for p in prompts})
            by = {c: [p for p in prompts if p["category"] == c] for c in cats}
            sub, i = [], 0
            while len(sub) < a.subset:
                c = cats[i % len(cats)]
                sub.append(by[c][(i // len(cats)) * 3 % len(by[c])])
                i += 1
            result["prompts"] = []
            for p in sub:
                body = {"model": "m", **chat_body(p["messages"]), "temperature": 0,
                        "max_tokens": a.max_tokens, "logprobs": True, "top_logprobs": 5}
                r = post(a.port, body, None, "/v1/chat/completions")
                if r["error"]:
                    result["prompts"].append({"id": p["id"], "error": r["error"]})
                    continue
                ch = r["reply"]["choices"][0]
                result["prompts"].append({"id": p["id"], "logprobs": ch["logprobs"]["content"],
                                          "finish": ch.get("finish_reason")})
        else:
            # stratified subset: one prompt from each category in turn
            cats = sorted({p["category"] for p in prompts})
            by = {c: [p for p in prompts if p["category"] == c] for c in cats}
            sub = []
            i = 0
            while len(sub) < a.subset:
                c = cats[i % len(cats)]
                sub.append(by[c][(i // len(cats)) * 3 % len(by[c])])
                i += 1
            result["subset"] = [p["id"] for p in sub]
            result["cells"] = []
            # Every width's shapes captured once, untimed, before anything is measured.
            for w in sorted({int(x) for x in a.widths.split(",")}):
                barrier = threading.Barrier(w) if w > 1 else None
                ts = [threading.Thread(target=post, args=(a.port, {
                    "model": "m", **chat_body(sub[i]["messages"]),
                    "temperature": 0, "max_tokens": 24}, barrier, "/v1/chat/completions"))
                    for i in range(w)]
                [t.start() for t in ts]
                [t.join() for t in ts]
            for rep in range(a.repeats):
                for w in (int(x) for x in a.widths.split(",")):
                    t0 = time.monotonic()
                    reqs = []
                    for g in range(0, len(sub), w):
                        group = sub[g:g + w]
                        barrier = threading.Barrier(len(group)) if len(group) > 1 else None
                        res = [None] * len(group)

                        def one(i, p):
                            body = {"model": "m", **chat_body(p["messages"]),
                                    "temperature": 0, "max_tokens": a.max_tokens, "stream": True,
                                    "stream_options": {"include_usage": True}}
                            res[i] = {"id": p["id"], "category": p["category"],
                                      **post(a.port, body, barrier, "/v1/chat/completions")}

                        ts = [threading.Thread(target=one, args=(i, p)) for i, p in enumerate(group)]
                        [t.start() for t in ts]
                        [t.join() for t in ts]
                        reqs += res
                    wall = time.monotonic() - t0
                    toks = sum((r.get("usage") or {}).get("completion_tokens", 0) for r in reqs)
                    dec = sum(max(0, (r.get("usage") or {}).get("completion_tokens", 1) - 1) for r in reqs)
                    dsec = [r["decode_seconds"] for r in reqs if r.get("decode_seconds")]
                    cell = {"repeat": rep, "width": w, "wall": wall, "completion_tokens": toks,
                            "requests": reqs,
                            "per_request_decode_tps": [
                                (r["usage"]["completion_tokens"] - 1) / r["decode_seconds"]
                                for r in reqs if r.get("decode_seconds") and r.get("usage")]}
                    result["cells"].append(cell)
                    errs = [r["error"] for r in reqs if r.get("error")]
                    rates = cell["per_request_decode_tps"]
                    print(f"C{w} rep{rep}: tokens={toks} wall={wall:.1f}s mean per-request decode "
                          f"{sum(rates) / max(1, len(rates)):.2f} tok/s; aggregate "
                          f"{w * sum(rates) / max(1, len(rates)):.2f}; errors={errs[:2]}", flush=True)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(180)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        result["returncode"] = proc.returncode
        log.close()
        for line in (out / "runtime.log").read_text(errors="replace").splitlines():
            if "serving final m:" in line:
                try:
                    result["final_stats"] = json.loads(line.split("serving final m:", 1)[1])
                except ValueError:
                    pass
        (out / f"{a.mode}.json").write_text(json.dumps(result, indent=1))
        if not a.keep_data:
            shutil.rmtree(data, ignore_errors=True)  # spill and state: gigabytes a run
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
