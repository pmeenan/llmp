#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""D3a-h's drafter measure: DSpark draft acceptance against its target's greedy tokens.

    d3ah_dspark.py run --tree TREE --runtime BIN --out DIR --label L [--env NAME=VALUE ...]
    d3ah_dspark.py gate --prereg PREREG.json --exact DIR/L1.json --candidate DIR/L2.json
                        [--exact-repeat DIR/L3.json] [--report OUT.json]

`run` serves DeepSeek V4 with DSpark (speed_gate's `deepseek` configuration) through
`llmp-runtime chat`: eight fresh greedy turns of 256 tokens (six of speed_gate's
rewrite prompts at 3,000 characters of its corpus, its two open quality prompts), and writes
each turn's drafted and accepted tokens and generated IDs. The target's arithmetic is
the same in both arms (its serving policy), so the truth a draft is checked against is
the same target; only the drafter stage's policy differs (LLMP_DIAGNOSTIC_DRAFTER_POLICY
with the paid startup tuple in both arms). `gate` applies prereg-d3ah-quality.json's
`dspark` bounds to the aggregate acceptance (accepted / drafted over all turns).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time


def run(args: argparse.Namespace) -> int:
    tree = pathlib.Path(args.tree).resolve()
    sys.path.insert(0, str(tree / "tools"))
    import speed_gate  # noqa: E402

    out = pathlib.Path(args.out)
    work = out / f"work-{args.label}"
    work.mkdir(parents=True, exist_ok=True)
    share = pathlib.Path("~/.local/share/llmp").expanduser()
    family = speed_gate.FAMILIES["deepseek"]
    config = work / "node.toml"
    text = speed_gate.config_text(family, share, work / "data", 18998)
    if args.prefill_chunk:
        if "prefill_chunk = 4096\n" not in text:
            raise SystemExit("the deepseek configuration no longer sets prefill_chunk = 4096")
        text = text.replace("prefill_chunk = 4096\n", f"prefill_chunk = {args.prefill_chunk}\n")
    config.write_text(text)
    corpus = speed_gate.load_corpus(pathlib.Path(args.corpus).expanduser())
    # --turns 8: the first eight-turn set (six rewrites, two open prompts); more turns add
    # rewrite prompts at further corpus indices (the S1 re-gate's wider set).
    prompts = [speed_gate.prompt(corpus, index, 3000) for index in range(1, args.turns - 1)]
    prompts += list(speed_gate.QUALITY_PROMPTS[:2])
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLMP_DIAGNOSTIC_")}
    switches = dict(pair.split("=", 1) for pair in args.env or [])
    env.update(switches, CUDA_DISABLE_PTX_JIT="1")
    report = work / "report.json"
    command = [args.runtime, "--config", str(config), "--anchor", str(work / "enrollment"),
               "chat", "--fresh", "--max-tokens", "256", "--report", str(report)]
    for text in prompts:
        command += ["--turn", family.model, text]
    started = time.monotonic()
    with open(work / "runtime.log", "wb") as log:
        rc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                            timeout=5400).returncode
    record = {"format": "llmp-d3ah-dspark/1", "label": args.label, "rc": rc,
              "seconds": time.monotonic() - started,
              "runtime_sha256": hashlib.sha256(pathlib.Path(args.runtime).read_bytes()).hexdigest(),
              "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
              "runtime_env": switches, "turns_requested": args.turns,
              "prefill_chunk": args.prefill_chunk or 4096,
              "prompts_sha256": hashlib.sha256(json.dumps(prompts).encode()).hexdigest()}
    if rc == 0:
        body = json.loads(report.read_text())
        turns = body["turns"] if isinstance(body, dict) and "turns" in body else body
        record["turns"] = [{"drafted": t["drafted"], "accepted": t["accepted"], "steps": t["steps"],
                            "generated": t["generated"],
                            "tokens_sha256": hashlib.sha256(
                                json.dumps(t["tokens"]).encode()).hexdigest()}
                           for t in turns]
        drafted = sum(t["drafted"] for t in record["turns"])
        accepted = sum(t["accepted"] for t in record["turns"])
        record["drafted"], record["accepted"] = drafted, accepted
        record["acceptance"] = accepted / drafted if drafted else 0.0
    (out / f"{args.label}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: record.get(k) for k in ("label", "rc", "drafted", "accepted",
                                                  "acceptance")}))
    return rc


def gate(args: argparse.Namespace) -> int:
    raw = pathlib.Path(args.prereg).read_bytes()
    bounds = json.loads(raw)["families"][args.family]["bounds"]
    exact = json.loads(pathlib.Path(args.exact).read_text())
    cand = json.loads(pathlib.Path(args.candidate).read_text())
    drop = 100 * (exact["acceptance"] - cand["acceptance"])
    checks = [{"bound": "max_acceptance_drop_pp", "value": drop,
               "limit": bounds["max_acceptance_drop_pp"],
               "pass": drop <= bounds["max_acceptance_drop_pp"]}]
    same_tokens = sum(a["tokens_sha256"] == b["tokens_sha256"]
                      for a, b in zip(exact["turns"], cand["turns"]))
    report = {"format": "llmp-d3ah-dspark-gate/1",
              "prereg_sha256": hashlib.sha256(raw).hexdigest(),
              "exact": {k: exact[k] for k in ("acceptance", "drafted", "accepted", "runtime_env")},
              "candidate": {k: cand[k] for k in ("acceptance", "drafted", "accepted",
                                                 "runtime_env")},
              "turns_with_equal_tokens": same_tokens, "turns": len(exact["turns"]),
              "checks": checks, "pass": all(c["pass"] for c in checks)}
    if args.report:
        pathlib.Path(args.report).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return 0 if report["pass"] else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tree", required=True)
    r.add_argument("--runtime", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--label", required=True)
    r.add_argument("--corpus",
                   default="~/.local/share/llmp/m36-baselines/inputs/corpus-1facc957.md")
    r.add_argument("--env", action="append")
    r.add_argument("--turns", type=int, default=8, help="fresh turns (at least 3)")
    r.add_argument("--prefill-chunk", type=int, default=0,
                   help="replace the configuration's prefill chunk (a quality-neutral arm)")
    g = sub.add_parser("gate")
    g.add_argument("--prereg", required=True)
    g.add_argument("--exact", required=True)
    g.add_argument("--candidate", required=True)
    g.add_argument("--report")
    g.add_argument("--family", default="dspark")
    args = p.parse_args()
    return run(args) if args.cmd == "run" else gate(args)


if __name__ == "__main__":
    sys.exit(main())
