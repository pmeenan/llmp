#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""T6a-3's end-to-end checks and speed of device-scored logprobs (prereg-scores.json).

    scores.py run   --runtime R --config-template T --model NAME --label old|new --out FILE
                    [--share DIR] [--port P] [--corpus C]
    scores.py speed --runtime R --config-template T --model NAME --label old|new --out FILE
                    [--share DIR] [--port P] [--corpus C]
    scores.py judge --old FILE --new FILE

`run` serves one model and asks the literal completions route, one request at
a time unless said otherwise:
  prompt   the ~4,096-token prompt with max_tokens 0: prompt_logprobs 5 (the
           device's on the new arm) and prompt_logprobs 21 (the host's);
  greedy   32 tokens greedy with logprobs 5 from four short prompts;
  sampled  32 tokens at temperature 0.7, top-p 0.95, seeds 1-4: with
           logprobs 5, without logprobs, and with logprobs 21;
  leak     A (seed 11, logprobs 5) released with B (seed 12, logprobs 5),
           then with B (seed 13, logprobs 3), twice each.
`speed` times (a) three prompt_logprobs-5 requests over the long prompt and
(b) C1/C2/C4 cohorts of logprobs-5 sampled requests of 128 tokens (tok/s a
request: its tokens over its wall time; the literal route answers whole).
`judge` applies the prereg's bounds.
"""

from __future__ import annotations

import argparse
import http.client
import json
import pathlib
import re
import sys
import tempfile
import threading
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "tools"))
import speed_gate as sg  # noqa: E402

BOUND = 3e-5
LONG_CHARS = 16000
SHORT = [
    "The history of the printing press begins",
    "In a small village by the sea there lived",
    "The three laws of thermodynamics are",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
]
SAMPLED = {"temperature": 0.7, "top_p": 0.95}


def complete(port: int, body: dict, barrier: threading.Barrier | None = None) -> dict:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
    try:
        payload = json.dumps(body).encode()
        if barrier is not None:
            barrier.wait()
        start = time.monotonic()
        conn.request("POST", "/v1/completions", payload, {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read()
        wall = time.monotonic() - start
        if response.status != 200:
            return {"error": f"HTTP {response.status}: {data[:300]!r}", "wall": wall}
        out = json.loads(data)
        choice = out["choices"][0]
        return {"error": None, "wall": wall, "text": choice.get("text"),
                "logprobs": choice.get("logprobs"), "prompt_logprobs":
                choice.get("prompt_logprobs") or out.get("prompt_logprobs"),
                "usage": out.get("usage")}
    except Exception as e:  # recorded; judge fails the check
        return {"error": f"{type(e).__name__}: {e}"}
    finally:
        conn.close()


def timed(port: int, body: dict, barrier: threading.Barrier) -> dict:
    """A literal completion (the route answers whole, stream=false): its
    tokens a second over its wall time (a short prompt, so mostly decode)."""
    r = complete(port, body, barrier)
    tokens = (r.get("usage") or {}).get("completion_tokens") or 0
    if r.get("error") or tokens < 2:
        return {"error": r.get("error") or "no decode", "tokens": tokens}
    return {"error": None, "tokens": tokens, "wall": r["wall"], "tok_s": tokens / r["wall"]}


def together(port: int, bodies: list[dict], fn=complete) -> list[dict]:
    barrier = threading.Barrier(len(bodies))
    out: list[dict | None] = [None] * len(bodies)

    def go(i: int) -> None:
        out[i] = fn(port, bodies[i], barrier)

    threads = [threading.Thread(target=go, args=(i,)) for i in range(len(bodies))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out  # type: ignore[return-value]


def serve(args: argparse.Namespace, work) -> dict:
    share = pathlib.Path(args.share).expanduser().resolve()
    template = pathlib.Path(args.config_template).read_text()
    corpus = sg.load_corpus(pathlib.Path(args.corpus).expanduser())
    result: dict = {"label": args.label, "runtime": str(args.runtime),
                    "runtime_sha256": sg.sha256_file(pathlib.Path(args.runtime)),
                    "model": args.model}
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = pathlib.Path(tmp)
        data = run_dir / "data"
        data.mkdir()
        config = run_dir / "config.toml"
        config.write_text(sg.render_config(template, share, data, args.port))
        service = sg.Service(pathlib.Path(args.runtime), config, run_dir, args.port, {})
        try:
            result["ready_s"] = service.wait_ready()
            work(args.port, args.model, sg.passage(corpus, 3, LONG_CHARS), result)
        finally:
            result["stop"] = service.stop()
            log = run_dir / "runtime.log"
            if log.exists():
                text = log.read_text(errors="replace")
                result["runtime_log_tail"] = text[-3000:]
                if not result.get("ready_s"):
                    print(text[-3000:], file=sys.stderr)
                counts = [int(m) for m in re.findall(r'"scored_rows":(\d+)', text)]
                result["scored_rows"] = max(counts) if counts else None
    pathlib.Path(args.out).write_text(json.dumps(result, indent=1))
    return result


def lit(model: str, prompt: str, max_tokens: int, **extra) -> dict:
    return {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, **extra}


def cmd_run(args: argparse.Namespace) -> int:
    def work(port: int, model: str, long: str, result: dict) -> None:
        result["prompt"] = {
            "device": complete(port, lit(model, long, 0, prompt_logprobs=5)),
            "host": complete(port, lit(model, long, 0, prompt_logprobs=21))}
        result["greedy"] = [complete(port, lit(model, p, 32, logprobs=5)) for p in SHORT]
        result["sampled"] = [
            {"seed": s, "scored": complete(port, lit(model, SHORT[s % 4], 32, logprobs=5, seed=s,
                                                     **SAMPLED)),
             "plain": complete(port, lit(model, SHORT[s % 4], 32, seed=s, **SAMPLED)),
             "host": complete(port, lit(model, SHORT[s % 4], 32, logprobs=21, seed=s, **SAMPLED))}
            for s in range(1, 5)]
        a = lit(model, SHORT[0], 32, logprobs=5, seed=11, **SAMPLED)
        result["leak"] = [
            {"peer": peer, "replies": together(port, [a, lit(model, SHORT[1], 32, seed=seed,
                                                             logprobs=top, **SAMPLED)])}
            for peer, (seed, top) in enumerate([(12, 5), (13, 3)] * 4)]

    result = serve(args, work)
    errors = [k for k in ("prompt",) for v in result.get(k, {}).values() if v.get("error")]
    print(f"{args.label}: written {args.out}; errors {errors}; scored_rows "
          f"{result.get('scored_rows')}")
    return 0


def cmd_speed(args: argparse.Namespace) -> int:
    def work(port: int, model: str, long: str, result: dict) -> None:
        complete(port, lit(model, SHORT[0], 8, logprobs=5))  # warm
        result["prompt_logprobs"] = [complete(port, lit(model, f"{i} {long}", 0,
                                                        prompt_logprobs=5)) for i in range(3)]
        for r in result["prompt_logprobs"]:
            r.pop("prompt_logprobs", None)
        result["decode"] = {}
        for width in (1, 2, 4):
            bodies = [lit(model, f"Request {i}. {SHORT[i % 4]}", 128, logprobs=5, seed=100 + i,
                          **SAMPLED) for i in range(width)]
            result["decode"][str(width)] = together(port, bodies, timed)

    result = serve(args, work)
    walls = [r.get("wall") for r in result.get("prompt_logprobs", [])]
    rates = {w: [r.get("tok_s") for r in rs] for w, rs in result.get("decode", {}).items()}
    print(f"{args.label}: prompt_logprobs walls {walls}; decode {rates}")
    return 0


def rows_of(reply: dict, key: str) -> list:
    if reply.get("error"):
        raise ValueError(reply["error"])
    lp = reply.get(key)
    if key == "logprobs":
        return list(zip(lp["tokens"], lp["token_logprobs"], lp["top_logprobs"]))
    return lp


def compare_rows(device: list, host: list, what: str, problems: list[str]) -> float:
    """vLLM prompt_logprobs rows ({token_id: {logprob, rank, decoded_token}}) or OpenAI
    logprobs triples; the largest difference."""
    worst = 0.0
    if len(device) != len(host):
        problems.append(f"{what}: {len(device)} rows against {len(host)}")
        return worst
    for i, (d, h) in enumerate(zip(device, host)):
        if d is None or h is None:
            if (d is None) != (h is None):
                problems.append(f"{what} row {i}: one side has no row")
            continue
        if isinstance(d, dict):
            dv = {k: v["logprob"] for k, v in d.items()}
            hv = {k: v["logprob"] for k, v in h.items()}
            for k, v in dv.items():
                if k in hv:
                    worst = max(worst, abs(v - hv[k]))
                elif all(abs(v - x) > BOUND for x in hv.values()):
                    problems.append(f"{what} row {i}: token {k} not in the host's top")
        else:
            (dt, dl, dtop), (ht, hl, htop) = d, h
            if dt != ht:
                problems.append(f"{what} row {i}: token {dt!r} against {ht!r}")
                continue
            worst = max(worst, abs(dl - hl))
            for k, v in (dtop or {}).items():
                if k in (htop or {}):
                    worst = max(worst, abs(v - htop[k]))
    if worst > BOUND:
        problems.append(f"{what}: largest difference {worst:.3g} above {BOUND}")
    return worst


def cmd_judge(args: argparse.Namespace) -> int:
    old = json.loads(pathlib.Path(args.old).read_text())
    new = json.loads(pathlib.Path(args.new).read_text())
    problems: list[str] = []
    report: dict = {}
    try:
        report["prompt_worst"] = compare_rows(rows_of(new["prompt"]["device"], "prompt_logprobs"),
                                              rows_of(new["prompt"]["host"], "prompt_logprobs"),
                                              "new prompt device/host", problems)
        report["greedy_worst"] = max(
            compare_rows(rows_of(n, "logprobs"), rows_of(o, "logprobs"), f"greedy {i}", problems)
            for i, (n, o) in enumerate(zip(new["greedy"], old["greedy"])))
        for i, (n, o) in enumerate(zip(new["greedy"], old["greedy"])):
            if n.get("text") != o.get("text"):
                problems.append(f"greedy {i}: text differs from main's")
        for s in new["sampled"]:
            if s["scored"].get("text") != s["plain"].get("text"):
                problems.append(f"sampled seed {s['seed']}: logprobs changed the draw")
        # Whether the two prompts' prefills join varies with arrival, and
        # with it A's prompt rows (its composition); the peer's seed and top
        # must not: A's replies under either peer are the same set, exactly.
        by_peer: dict[int, set] = {}
        for r in new["leak"]:
            a = r["replies"][0]
            if a.get("error"):
                problems.append(f"leak: {a['error']}")
                continue
            by_peer.setdefault(r["peer"] % 2, set()).add(json.dumps([a["text"], a["logprobs"]]))
        report["leak_compositions"] = {k: len(v) for k, v in by_peer.items()}
        if len(by_peer) != 2 or by_peer[0] != by_peer[1]:
            problems.append("leak: A's replies or scores differ between its peers")
    except (KeyError, TypeError, ValueError) as e:
        problems.append(f"incomplete record: {type(e).__name__}: {e}")
    if not new.get("scored_rows"):
        problems.append("the new arm scored no rows on the device")
    report["problems"] = problems
    print(json.dumps(report, indent=1))
    return 0 if not problems else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name, fn in (("run", cmd_run), ("speed", cmd_speed)):
        q = sub.add_parser(name)
        q.add_argument("--runtime", required=True)
        q.add_argument("--config-template", required=True)
        q.add_argument("--model", required=True)
        q.add_argument("--label", required=True, choices=["old", "new"])
        q.add_argument("--out", required=True)
        q.add_argument("--share", default="~/.local/share/llmp")
        q.add_argument("--port", type=int, default=18431)
        q.add_argument("--corpus", default="~/.local/share/llmp/m36-baselines/inputs/"
                       "corpus-1facc957.md")
        q.set_defaults(fn=fn)
    q = sub.add_parser("judge")
    q.add_argument("--old", required=True)
    q.add_argument("--new", required=True)
    q.set_defaults(fn=cmd_judge)
    args = p.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
