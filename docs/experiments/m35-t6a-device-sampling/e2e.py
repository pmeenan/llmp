#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""T6a-2's end-to-end checks of device-sampled decode over the chat route.

    e2e.py run --runtime R --config-template T --model NAME --label old|new --out FILE
               [--share DIR] [--port P] [--checks dist,greedy,repro]
    e2e.py judge --old FILE --new FILE [--json]

`run` serves one model from a fresh data directory (speed_gate.py's Service
and stream_chat) and asks, all at temperature > 0 unless said otherwise:

  dist    each of four prompt/parameter cells (prereg-e2e.json) with seeds
          0-255, one request at a time, two tokens: the first is drawn on the
          host from the prompt's row in both arms, the second by the arm's
          plain decode (the device sampler in the new arm, the host's in the
          old); a reply's text is its category;
  greedy  four prompts greedy (64 tokens) alone, and each released together
          with a sampled peer (C2: the old arm returns both owners' rows to
          the host, the new arm samples the peer on the device beside the
          greedy owner's argmax);
  repro   a pair of sampled owners A (seed 11) and B (seed 12) released
          together twice, then A with B at seed 13 twice (32 tokens): the
          same composition gives the same replies; A does not follow B's
          seed.

`judge` applies prereg-e2e.json's bounds to an old and a new run.
"""

from __future__ import annotations

import argparse
import collections
import http.client
import re
import json
import pathlib
import sys
import tempfile
import threading

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "tools"))
import speed_gate as sg  # noqa: E402

# The dist cells' literal prompts (the completions route: no chat template,
# so no reasoning preamble), each left mid-list so both tokens vary.
LITERAL = [
    "Here is a list of random English nouns: table, river, candle,",
    "My three favourite animals are the",
    "A short list of colours: red,",
    "Random words for a poem: moon,",
]
PROMPTS = [
    "Name one animal. Reply with the single word only.",
    "Pick a random color and say it in one word.",
    "Write the first word of a short story about the sea.",
    "Say a number between one and one hundred, as a word.",
]
# The dist cells: a prompt and the sampling parameters its draws use.
CELLS = [
    (0, {"temperature": 1.0}),
    (1, {"temperature": 1.0}),
    (2, {"temperature": 1.2, "top_p": 0.95, "top_k": 40}),
    (3, {"temperature": 1.2, "top_p": 0.95, "top_k": 40}),
]
SEEDS = 256


def body(model: str, prompt: str, max_tokens: int, params: dict, seed: int | None) -> dict:
    b = {"model": model, "stream": True, "max_tokens": max_tokens,
         "stream_options": {"include_usage": True},
         "messages": [{"role": "user", "content": prompt}], "temperature": 0}
    b.update(params)
    if seed is not None:
        b["seed"] = seed
    return b


def text_of(port: int, b: dict, barrier: threading.Barrier | None = None) -> dict:
    """One streamed request; its reply's text (reasoning then content)."""
    with tempfile.TemporaryDirectory() as tmp:
        raw = pathlib.Path(tmp) / "raw"
        record = sg.stream_chat(port, b, barrier, raw)
        text = []
        for line in raw.read_bytes().splitlines():
            line = line.strip()
            if not line.startswith(b"data: ") or line[6:] == b"[DONE]":
                continue
            event = json.loads(line[6:])
            for choice in event.get("choices", []):
                delta = choice.get("delta") or {}
                text.append((delta.get("reasoning") or "") + (delta.get("content") or ""))
    return {"error": record.get("error"), "text": "".join(text),
            "tokens": (record.get("usage") or {}).get("completion_tokens")}


def completion_text(port: int, model: str, prompt: str, params: dict, seed: int) -> dict:
    """One literal completion of two tokens: its text."""
    b = {"model": model, "prompt": prompt, "max_tokens": 2, "seed": seed, **params}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        conn.request("POST", "/v1/completions", json.dumps(b).encode(),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read()
        if response.status != 200:
            return {"error": f"HTTP {response.status}: {data[:300]!r}", "text": ""}
        return {"error": None, "text": json.loads(data)["choices"][0]["text"]}
    except Exception as e:  # recorded; judge fails the cell
        return {"error": f"{type(e).__name__}: {e}", "text": ""}
    finally:
        conn.close()


def together(port: int, bodies: list[dict]) -> list[dict]:
    barrier = threading.Barrier(len(bodies))
    out: list[dict | None] = [None] * len(bodies)

    def go(i: int) -> None:
        out[i] = text_of(port, bodies[i], barrier)

    threads = [threading.Thread(target=go, args=(i,)) for i in range(len(bodies))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out  # type: ignore[return-value]


def cmd_run(args: argparse.Namespace) -> int:
    share = pathlib.Path(args.share).expanduser().resolve()
    template = pathlib.Path(args.config_template).read_text()
    checks = set(args.checks.split(","))
    result: dict = {"label": args.label, "runtime": str(args.runtime),
                    "runtime_sha256": sg.sha256_file(pathlib.Path(args.runtime)),
                    "model": args.model, "checks": sorted(checks)}
    with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
        run_dir = pathlib.Path(tmp)
        data = run_dir / "data"
        data.mkdir()
        config = run_dir / "config.toml"
        config.write_text(sg.render_config(template, share, data, args.port))
        service = sg.Service(pathlib.Path(args.runtime), config, run_dir, args.port, {})
        try:
            result["ready_s"] = service.wait_ready()
            port = args.port
            if "dist" in checks:
                # Seeds 0-255; the old arm also 256-511, the host's own spread.
                for key, first in (("dist", 0), ("dist_b", SEEDS)):
                    if key == "dist_b" and args.label != "old":
                        continue
                    result[key] = [
                        {"prompt": prompt, "params": params,
                         "replies": [completion_text(port, args.model, LITERAL[prompt], params, s)
                                     for s in range(first, first + SEEDS)]}
                        for prompt, params in CELLS]
            if "greedy" in checks:
                solo = [text_of(port, body(args.model, p, 64, {}, None)) for p in PROMPTS]
                mixed = []
                for i, p in enumerate(PROMPTS):
                    peer = body(args.model, PROMPTS[(i + 1) % 4], 64, {"temperature": 1.0}, 5 + i)
                    mixed.append(together(port, [body(args.model, p, 64, {}, None), peer]))
                result["greedy"] = {"solo": solo, "mixed": mixed}
            if "repro" in checks:
                a = body(args.model, PROMPTS[0], 32, {"temperature": 1.0}, 11)
                runs = []
                for peer_seed in (12, 12, 13, 13):
                    b = body(args.model, PROMPTS[1], 32, {"temperature": 1.0}, peer_seed)
                    runs.append({"peer_seed": peer_seed, "replies": together(port, [a, b])})
                result["repro"] = runs
        finally:
            result["stop"] = service.stop()
            log = run_dir / "runtime.log"
            if log.exists():
                text = log.read_text(errors="replace")
                result["runtime_log_tail"] = text[-4000:]
                if not result.get("ready_s"):
                    print(text[-3000:], file=sys.stderr)
                # The final report's device-sampled tokens (absent before T6a-2).
                counts = [int(m) for m in re.findall(r'"sampled_tokens":(\d+)', text)]
                result["sampled_tokens"] = max(counts) if counts else None
    pathlib.Path(args.out).write_text(json.dumps(result, indent=1))
    errors = [r for c in result.get("dist", []) for r in c["replies"] if r["error"]]
    print(f"{args.label}: {len(errors)} errors; written {args.out}")
    return 0 if not errors else 1


def tv(a: list[str], b: list[str]) -> float:
    ca, cb = collections.Counter(a), collections.Counter(b)
    return 0.5 * sum(abs(ca[k] / len(a) - cb[k] / len(b)) for k in set(ca) | set(cb))


def chi_square_z(a: list[str], b: list[str]) -> tuple[float, int]:
    """Two-sample chi-square homogeneity of two category samples, categories
    whose pooled expected count is below 5 merged into one, as
    Wilson-Hilferty's normal deviate z (T6a-1's statistic), and the
    categories it kept."""
    ca, cb = collections.Counter(a), collections.Counter(b)
    na, nb = len(a), len(b)
    kept, other = [], [0, 0]
    for k in set(ca) | set(cb):
        pooled = ca[k] + cb[k]
        if min(pooled * na, pooled * nb) / (na + nb) >= 5:
            kept.append((ca[k], cb[k]))
        else:
            other[0] += ca[k]
            other[1] += cb[k]
    if sum(other):
        kept.append(tuple(other))
    if len(kept) < 2:
        return 0.0, len(kept)
    stat = 0.0
    for x, y in kept:
        pooled = x + y
        for observed, n in ((x, na), (y, nb)):
            expected = pooled * n / (na + nb)
            stat += (observed - expected) ** 2 / expected
    df = len(kept) - 1
    z = ((stat / df) ** (1 / 3) - (1 - 2 / (9 * df))) / (2 / (9 * df)) ** 0.5
    return z, len(kept)


def cmd_judge(args: argparse.Namespace) -> int:
    old = json.loads(pathlib.Path(args.old).read_text())
    new = json.loads(pathlib.Path(args.new).read_text())
    prereg = json.loads((pathlib.Path(__file__).parent / "prereg-e2e.json").read_text())
    gate = prereg["gates"]["distribution"]
    bound = gate["bound_z"]
    verdict: dict = {"model": new["model"], "fails": []}
    fails = verdict["fails"]
    for run in (old, new):
        for c in run.get("dist", []):
            if any(r["error"] for r in c["replies"]):
                fails.append(f"{run['label']} dist cell {c['prompt']} has errors")
    if "dist" in old and "dist" in new:
        if not new.get("sampled_tokens"):
            fails.append("the new arm drew no token on the device (sampled_tokens)")
        cells = []
        informative = 0
        for o, ob, n in zip(old["dist"], old["dist_b"], new["dist"]):
            ot, obt = [r["text"] for r in o["replies"]], [r["text"] for r in ob["replies"]]
            nt = [r["text"] for r in n["replies"]]
            z, kept = chi_square_z(ot, nt)
            z_null, kept_null = chi_square_z(ot, obt)
            informative += kept >= gate["min_categories"]
            cells.append({"prompt": o["prompt"], "params": o["params"], "z": round(z, 3),
                          "z_host_vs_host": round(z_null, 3), "categories": kept,
                          "tv": round(tv(ot, nt), 4), "tv_host_vs_host": round(tv(ot, obt), 4),
                          "same_reply_same_seed": sum(1 for x, y in zip(ot, nt) if x == y)})
            if z > bound:
                fails.append(f"dist cell {o['prompt']}: z {z:.3f} > {bound}")
            if z_null > bound:
                fails.append(f"dist cell {o['prompt']}: host-vs-host z {z_null:.3f} > {bound}")
        if informative < gate["min_informative_cells"]:
            fails.append(f"only {informative} dist cells kept {gate['min_categories']}+ categories")
        verdict["dist"] = cells
    if "greedy" in old and "greedy" in new:
        g_old, g_new = old["greedy"], new["greedy"]
        solo = [x["text"] == y["text"] for x, y in zip(g_old["solo"], g_new["solo"])]
        mixed = [x[0]["text"] == y[0]["text"] for x, y in zip(g_old["mixed"], g_new["mixed"])]
        verdict["greedy"] = {"solo_equal": solo, "mixed_equal": mixed}
        if not all(solo):
            fails.append("greedy solo replies differ from main's")
        if not all(mixed):
            fails.append("greedy replies beside a sampled peer differ from main's")
    if "repro" in new:
        runs = new["repro"]
        a = [r["replies"][0]["text"] for r in runs]
        b = [r["replies"][1]["text"] for r in runs]
        verdict["repro"] = {"a_same_12": a[0] == a[1], "a_same_13": a[2] == a[3],
                            "b_same_12": b[0] == b[1], "b_same_13": b[2] == b[3],
                            "a_same_across_peer_seeds": a[0] == a[2],
                            "b_differs_by_seed": b[0] != b[2]}
        r = verdict["repro"]
        if not (r["a_same_12"] and r["a_same_13"] and r["b_same_12"] and r["b_same_13"]):
            fails.append("a fixed composition's sampled replies are not reproducible")
        if not r["a_same_across_peer_seeds"]:
            fails.append("an owner's reply follows its peer's seed")
    verdict["pass"] = not fails
    print(json.dumps(verdict, indent=1) if args.json else
          ("PASS" if not fails else "FAIL: " + "; ".join(fails)))
    return 0 if not fails else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--runtime", required=True)
    r.add_argument("--config-template", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--label", required=True, choices=("old", "new"))
    r.add_argument("--out", required=True)
    r.add_argument("--share", default="~/.local/share/llmp")
    r.add_argument("--scratch", default=None)
    r.add_argument("--port", type=int, default=18431)
    r.add_argument("--checks", default="dist,greedy,repro")
    j = sub.add_parser("judge")
    j.add_argument("--old", required=True)
    j.add_argument("--new", required=True)
    j.add_argument("--json", action="store_true")
    args = parser.parse_args()
    return cmd_run(args) if args.cmd == "run" else cmd_judge(args)


if __name__ == "__main__":
    sys.exit(main())
