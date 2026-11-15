#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""SampSpec's end-to-end checks of sampled speculation (prereg.json).

    spec_e2e.py run --runtime R --family F --mode device|host|plain --label L --out FILE
                    [--seed-first N] [--checks dist,greedy,repro] [--share DIR] [--port P]
    spec_e2e.py judge --plain A --plain-b B --spec C [--host D] [--json]
    spec_e2e.py greedy --old FILE --new FILE
    spec_e2e.py repro --run FILE

`run` serves tools/speed_gate.py's family F (its v1 artifacts, drafter and
history settings) from a fresh data directory with
LLMP_DIAGNOSTIC_SAMPLED_SPECULATION=MODE and asks:

  dist    four literal-completion cells (CELLS) with seeds N..N+255, eight
          tokens a request, four requests in flight (a request's draws
          depend only on its seed and position, never on its peers); a
          reply's first three words are its categories;
  greedy  four chat prompts greedy (64 tokens) alone, and each beside a
          sampled peer (temperature 1), as T6a-2's e2e.py;
  repro   T6a-2's pairs: owners A (seed 11) and B (seed 12) together twice,
          then A beside B at seed 13 twice (32 tokens).

The runtime's final report's speculation counts (speculative units,
drafted, accepted, device-sampled tokens) are recorded for the acceptance
report.

`judge` applies prereg.json's distribution bound per cell and word: the
speculative arm C (seeds 256-511) against plain decode A (seeds 0-255),
and the null plain B (seeds 256-511) against A; C against B is paired by
seed (same keys), reported as the share of identical replies.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import pathlib
import re
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tools"))
sys.path.insert(0, str(HERE.parent / "m35-t6a-device-sampling"))
import speed_gate as sg  # noqa: E402
import e2e as t6a  # noqa: E402

# Two cells whose prompt repeats itself (history copies and drafters are
# mostly kept) and two open ones (mostly refused), each at two settings.
LITERAL = [
    "red, green, blue, red, green, blue, red, green, blue, red, green,",
    "for i in range(10):\n    print(i)\nfor i in range(10):\n    print(i)\nfor i in range(10):\n",
    "Here is a list of random English nouns: table, river, candle,",
    "Random words for a poem: moon,",
]
CELLS = [
    (0, {"temperature": 1.0}),
    (1, {"temperature": 0.8, "top_p": 0.95, "top_k": 40}),
    (2, {"temperature": 1.0}),
    (3, {"temperature": 1.2, "top_p": 0.95, "top_k": 40, "min_p": 0.02}),
]
SEEDS = 256
TOKENS = 8
WORDS = 3
MODE_ENV = "LLMP_DIAGNOSTIC_SAMPLED_SPECULATION"


def completion(port: int, model: str, prompt: str, params: dict, seed: int) -> dict:
    b = {"model": model, "prompt": prompt, "max_tokens": TOKENS, "seed": seed, **params}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        conn.request("POST", "/v1/completions", json.dumps(b).encode(),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read()
        if response.status != 200:
            return {"seed": seed, "error": f"HTTP {response.status}: {data[:300]!r}", "text": ""}
        return {"seed": seed, "error": None, "text": json.loads(data)["choices"][0]["text"]}
    except Exception as e:  # recorded; judge fails the cell
        return {"seed": seed, "error": f"{type(e).__name__}: {e}", "text": ""}
    finally:
        conn.close()


def chat_completion(port: int, model: str, prompt: str, params: dict, seed: int) -> dict:
    """The chat route's reply to "continue" a cell's text (a model whose literal
    route does not speculate, DeepSeek's: --route chat)."""
    b = t6a.body(model, "Continue this text with a few more words, no preamble:\n" + prompt,
                 TOKENS, params, seed)
    out = t6a.text_of(port, b)
    return {"seed": seed, "error": out["error"], "text": out["text"]}


def counts_of(text: str) -> dict:
    out = {}
    for key in ("speculative_units", "drafted", "accepted", "sampled_tokens", "sampled_verify_rows",
                "greedy_tokens"):
        found = [int(m) for m in re.findall(rf'"{key}":(\d+)', text)]
        out[key] = max(found) if found else None
    return out


def cmd_run(args: argparse.Namespace) -> int:
    family = sg.FAMILIES[args.family]
    share = pathlib.Path(args.share).expanduser().resolve()
    checks = set(args.checks.split(","))
    env = {MODE_ENV: args.mode} if args.mode else {}
    result: dict = {"label": args.label, "runtime": str(args.runtime), "mode": args.mode,
                    "runtime_sha256": sg.sha256_file(pathlib.Path(args.runtime)),
                    "family": args.family, "seed_first": args.seed_first, "route": args.route,
                    "concurrency": args.concurrency,
                    "checks": sorted(checks)}
    with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
        run_dir = pathlib.Path(tmp)
        data = run_dir / "data"
        data.mkdir()
        config = run_dir / "config.toml"
        config.write_text(sg.render_config(sg.config_template(family), share, data, args.port))
        service = sg.Service(pathlib.Path(args.runtime), config, run_dir, args.port, env)
        try:
            result["ready_s"] = service.wait_ready()
            port, model = args.port, family.model
            if "dist" in checks:
                cells = []
                with concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
                    for prompt, params in CELLS:
                        seeds = range(args.seed_first, args.seed_first + SEEDS)
                        ask = chat_completion if args.route == "chat" else completion
                        replies = list(pool.map(
                            lambda s, p=prompt, q=params: ask(port, model, LITERAL[p], q, s),
                            seeds))
                        cells.append({"prompt": prompt, "params": params, "replies": replies})
                result["dist"] = cells
            if "greedy" in checks:
                solo = [t6a.text_of(port, t6a.body(model, p, 64, {}, None)) for p in t6a.PROMPTS]
                mixed = []
                for i, p in enumerate(t6a.PROMPTS):
                    peer = t6a.body(model, t6a.PROMPTS[(i + 1) % 4], 64, {"temperature": 1.0}, 5 + i)
                    mixed.append(t6a.together(port, [t6a.body(model, p, 64, {}, None), peer]))
                result["greedy"] = {"solo": solo, "mixed": mixed}
            if "repro" in checks:
                a = t6a.body(model, t6a.PROMPTS[0], 32, {"temperature": 1.0}, 11)
                runs = []
                for peer_seed in (12, 12, 13, 13):
                    b = t6a.body(model, t6a.PROMPTS[1], 32, {"temperature": 1.0}, peer_seed)
                    runs.append({"peer_seed": peer_seed, "replies": t6a.together(port, [a, b])})
                result["repro"] = runs
        finally:
            result["stop"] = service.stop()
            log = run_dir / "runtime.log"
            if log.exists():
                text = log.read_text(errors="replace")
                result["runtime_log_tail"] = text[-4000:]
                if not result.get("ready_s"):
                    print(text[-3000:], file=sys.stderr)
                result["counts"] = counts_of(text)
    pathlib.Path(args.out).write_text(json.dumps(result, indent=1))
    errors = [r for c in result.get("dist", []) for r in c["replies"] if r["error"]]
    print(f"{args.label}: {len(errors)} errors; counts {result.get('counts')}; written {args.out}")
    return 0 if not errors and result.get("ready_s") else 1


def words_of(text: str) -> list[str]:
    found = re.findall(r"\w+", text.lower())
    return (found + ["<none>"] * WORDS)[:WORDS]


def cmd_judge(args: argparse.Namespace) -> int:
    prereg = json.loads((HERE / "prereg.json").read_text())
    bound = prereg["gates"]["distribution"]["bound_z"]
    min_categories = prereg["gates"]["distribution"]["min_categories"]
    load = lambda p: json.loads(pathlib.Path(p).read_text())  # noqa: E731
    plain, plain_b, spec = load(args.plain), load(args.plain_b), load(args.spec)
    host = load(args.host) if args.host else None
    # Each arm is what it says: its mode and seeds, and C's verify drawn on
    # the device (prereg device_path), else the comparison is vacuous.
    want = [(plain, "plain", 0), (plain_b, "plain", SEEDS), (spec, "device", SEEDS)]
    if host:
        want.append((host, "host", SEEDS))
    problems = [f"{run['label']}: mode {run.get('mode')} seeds {run.get('seed_first')}"
                for run, mode, first in want
                if run.get("mode") != mode or run.get("seed_first") != first
                or run.get("route", "completions") != plain.get("route", "completions")]
    counts = spec.get("counts") or {}
    if not (counts.get("speculative_units") or 0) or not (counts.get("sampled_verify_rows") or 0):
        problems.append("C verified no row on the device")
    rows, ok, informative = [], not problems, 0
    for c in range(len(CELLS)):
        replies = {k: [r for r in run["dist"][c]["replies"]] for k, run in
                   (("a", plain), ("b", plain_b), ("c", spec)) + ((("d", host),) if host else ())}
        if any(r["error"] for rs in replies.values() for r in rs):
            ok = False
        cell_informative = False
        for w in range(WORDS):
            cat = {k: [words_of(r["text"])[w] for r in rs] for k, rs in replies.items()}
            z_spec, kept = t6a.chi_square_z(cat["c"], cat["a"])
            z_null, _ = t6a.chi_square_z(cat["b"], cat["a"])
            z_host = t6a.chi_square_z(cat["d"], cat["a"])[0] if host else None
            cell_informative = cell_informative or kept >= min_categories
            fail = z_spec > bound or z_null > bound or (z_host is not None and z_host > bound)
            ok = ok and not fail
            rows.append({"cell": c, "word": w, "categories": kept, "z_spec": round(z_spec, 3),
                         "z_null": round(z_null, 3),
                         "z_host": None if z_host is None else round(z_host, 3),
                         "tv_spec": round(t6a.tv(cat["c"], cat["a"]), 4), "pass": not fail})
        informative += cell_informative
        same = sum(x["text"] == y["text"] for x, y in zip(replies["c"], replies["b"]))
        rows.append({"cell": c, "paired_same_text": same / SEEDS})
    ok = ok and informative >= prereg["gates"]["distribution"]["min_informative_cells"]
    report = {"pass": ok, "problems": problems, "informative_cells": informative, "rows": rows,
              "counts": {k: run.get("counts") for k, run in
                         (("plain", plain), ("plain_b", plain_b), ("spec", spec), ("host", host))
                         if run}}
    print(json.dumps(report, indent=1) if args.json else
          "\n".join(json.dumps(r) for r in rows) + f"\npass={ok} informative={informative}\n"
          + json.dumps(report["counts"]) + f"\nproblems={problems}")
    return 0 if ok else 1


def cmd_greedy(args: argparse.Namespace) -> int:
    old, new = (json.loads(pathlib.Path(p).read_text())["greedy"] for p in (args.old, args.new))
    same_solo = [a["text"] == b["text"] for a, b in zip(old["solo"], new["solo"])]
    same_mixed = [a[0]["text"] == b[0]["text"] for a, b in zip(old["mixed"], new["mixed"])]
    ok = all(same_solo) and all(same_mixed)
    print(json.dumps({"pass": ok, "solo": same_solo, "mixed": same_mixed}))
    return 0 if ok else 1


def cmd_repro(args: argparse.Namespace) -> int:
    """A fixed pair repeated gives the same replies; A's does not follow B's seed."""
    runs = json.loads(pathlib.Path(args.run).read_text())["repro"]
    text = [[r["text"] for r in run["replies"]] for run in runs]
    errors = [r["error"] for run in runs for r in run["replies"] if r["error"]]
    report = {"fixed": text[0] == text[1] and text[2] == text[3],
              "no_leak": text[0][0] == text[2][0], "errors": errors}
    report["pass"] = report["fixed"] and report["no_leak"] and not errors
    print(json.dumps(report))
    return 0 if report["pass"] else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--runtime", required=True)
    r.add_argument("--family", required=True, choices=sorted(sg.FAMILIES))
    r.add_argument("--mode", choices=("device", "host", "plain", ""), default="")
    r.add_argument("--label", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--seed-first", type=int, default=0)
    r.add_argument("--checks", default="dist")
    r.add_argument("--route", choices=("completions", "chat"), default="completions")
    # Requests in flight (a model whose wave form is "plain" speculates only
    # in a wave of one: DeepSeek's, --concurrency 1).
    r.add_argument("--concurrency", type=int, default=4)
    r.add_argument("--share", default="~/.local/share/llmp")
    r.add_argument("--port", type=int, default=sg.PORT)
    r.add_argument("--scratch", default=None)
    j = sub.add_parser("judge")
    j.add_argument("--plain", required=True)
    j.add_argument("--plain-b", required=True)
    j.add_argument("--spec", required=True)
    j.add_argument("--host")
    j.add_argument("--json", action="store_true")
    g = sub.add_parser("greedy")
    g.add_argument("--old", required=True)
    g.add_argument("--new", required=True)
    q = sub.add_parser("repro")
    q.add_argument("--run", required=True)
    args = p.parse_args()
    return {"run": cmd_run, "judge": cmd_judge, "greedy": cmd_greedy,
            "repro": cmd_repro}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
