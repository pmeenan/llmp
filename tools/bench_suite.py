#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Unified external benchmark harness for Spark Arena (`llama-benchy`) and `tool-eval-bench`.

Wraps community-standard OpenAI-compatible serving benchmarks against `llmp-runtime`
or reference engines (`vLLM`, `SGLang`, `llama-server`):

    bench_suite.py env-check [--venv DIR]
    bench_suite.py spark-arena --base-url URL --model MODEL --out DIR
                               [--tokenizer PATH] [--pp 2048] [--tg 128]
                               [--depths 0 8192 32768 100000] [--concurrency 1 4]
                               [--runs 3] [--warm-100k] [--llama-benchy BIN] [--dry-run]
    bench_suite.py agentic --base-url URL --out DIR
                           [--mode short|standard|hardmode] [--seed 42] [--trials 1]
                           [--perf] [--perf-preset long] [--needle] [--gsm8k]
                           [--mmlu-pro] [--ifeval] [--card]
                           [--hardware "NVIDIA DGX Spark (GB10)"]
                           [--tool-eval-bench BIN] [--dry-run]
    bench_suite.py compare-agentic --run-a ID --run-b ID --out DIR
                                   [--retest-diffs] [--trials 3]
                                   [--tool-eval-bench BIN] [--dry-run]

All profiles write structured JSON receipts (`llmp-bench-suite/1`) into `--out`
and support `--dry-run` for offline command-plan verification.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
from typing import Sequence

sys.dont_write_bytecode = True

RECEIPT_FORMAT = "llmp-bench-suite/1"
RECOMMENDED_PIP = "pip install 'tool-eval-bench[perf,card,hf]' tiktoken"


def resolve_bin(explicit: str | None, name: str, venv: str | None = None) -> str | None:
    if explicit:
        p = pathlib.Path(explicit)
        if p.parent != pathlib.Path(".") or "/" in explicit:
            resolved = p.resolve()
            return str(resolved) if resolved.is_file() and os.access(resolved, os.X_OK) else None
        return shutil.which(explicit)
    if venv:
        cand = (pathlib.Path(venv).resolve() / "bin" / name)
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return shutil.which(name)


def resolve_local_path(value: str | None) -> str | None:
    if not value:
        return None
    p = pathlib.Path(value)
    return str(p.resolve()) if p.exists() else value


def normalize_v1_url(url: str) -> str:
    base = url.rstrip("/")
    return base if base.endswith("/v1") else base + "/v1"


def normalize_root_url(url: str) -> str:
    base = url.rstrip("/")
    return base[:-3] if base.endswith("/v1") else base


def build_spark_arena_commands(args: argparse.Namespace, benchy: str) -> list[dict]:
    out_dir = pathlib.Path(args.out).resolve()
    v1_url = normalize_v1_url(args.base_url)
    tokenizer = resolve_local_path(args.tokenizer)
    base_cmd = [
        benchy,
        "--base-url", v1_url,
        "--model", args.model,
        "--pp", *[str(x) for x in args.pp],
        "--tg", *[str(x) for x in args.tg],
        "--depth", *[str(x) for x in args.depths],
        "--concurrency", *[str(x) for x in args.concurrency],
        "--runs", str(args.runs),
        "--no-cache",
        "--format", "md",
        "--save-result", str(out_dir / "llama-benchy.md"),
    ]
    if tokenizer:
        base_cmd.extend(["--tokenizer", tokenizer])
    steps = [{"name": "llama-benchy-cold", "cmd": base_cmd, "cwd": str(out_dir)}]
    if args.warm_100k:
        warm_cmd = [
            benchy,
            "--base-url", v1_url,
            "--model", args.model,
            "--pp", *[str(x) for x in args.pp],
            "--tg", *[str(x) for x in args.tg],
            "--depth", "100000",
            "--concurrency", *[str(x) for x in args.concurrency],
            "--runs", str(args.runs),
            "--enable-prefix-caching",
            "--format", "md",
            "--save-result", str(out_dir / "llama-benchy-warm100k.md"),
        ]
        if tokenizer:
            warm_cmd.extend(["--tokenizer", tokenizer])
        steps.append({"name": "llama-benchy-warm-100k", "cmd": warm_cmd, "cwd": str(out_dir)})
    return steps


def build_agentic_commands(args: argparse.Namespace, teb: str) -> list[dict]:
    out_dir = pathlib.Path(args.out).resolve()
    root_url = normalize_root_url(args.base_url)
    steps: list[dict] = []

    # Step 1: hard-gate serving/template/tool-wire fidelity before scoring.
    steps.append({
        "name": "probe",
        "cmd": [teb, "probe", "--check-tools", "--check-template", "--base-url", root_url],
        "cwd": str(out_dir),
    })

    # Step 2: tool-eval-bench scenario run (or bench with --perf).
    if args.perf:
        run_cmd = [teb, "bench", "--base-url", root_url, "--perf"]
        if args.perf_preset:
            run_cmd.extend(["--perf-preset", args.perf_preset])
    else:
        run_cmd = [teb, "run", "--base-url", root_url]
    if args.mode == "short":
        run_cmd.append("--short")
    elif args.mode == "hardmode":
        run_cmd.append("--hardmode")
    if args.seed is not None:
        run_cmd.extend(["--seed", str(args.seed)])
    if args.trials > 1:
        run_cmd.extend(["--trials", str(args.trials)])
    steps.append({"name": f"teb-{args.mode}", "cmd": run_cmd, "cwd": str(out_dir)})

    # Optional plugins (needle-in-a-haystack, GSM8K, MMLU-Pro clean, IFEval).
    if args.needle:
        steps.append({
            "name": "plugin-needle",
            "cmd": [teb, "plugin", "needle", "--base-url", root_url],
            "cwd": str(out_dir),
        })
    if args.gsm8k:
        cmd = [teb, "plugin", "gsm8k", "--base-url", root_url]
        if args.limit is not None:
            cmd.extend(["--limit", str(args.limit)])
        steps.append({"name": "plugin-gsm8k", "cmd": cmd, "cwd": str(out_dir)})
    if args.mmlu_pro:
        cmd = [teb, "plugin", "mmlu-pro", "--dataset", "clean", "--base-url", root_url]
        if args.limit is not None:
            cmd.extend(["--limit", str(args.limit)])
        steps.append({"name": "plugin-mmlu-pro", "cmd": cmd, "cwd": str(out_dir)})
    if args.ifeval:
        cmd = [teb, "plugin", "ifeval", "--base-url", root_url]
        if args.limit is not None:
            cmd.extend(["--limit", str(args.limit)])
        steps.append({"name": "plugin-ifeval", "cmd": cmd, "cwd": str(out_dir)})

    # Optional PNG + SVG card rendering.
    if args.card:
        steps.append({
            "name": "card-png",
            "cmd": [teb, "card", "--png", "--hardware", args.hardware],
            "cwd": str(out_dir),
        })
    return steps


def build_compare_commands(args: argparse.Namespace, teb: str) -> list[dict]:
    out_dir = pathlib.Path(args.out).resolve()
    cmd = [teb, "compare", resolve_local_path(args.run_a), resolve_local_path(args.run_b)]
    if args.retest_diffs:
        cmd.extend(["--retest-diffs", "--trials", str(args.trials)])
        if args.base_url:
            cmd.extend(["--base-url", normalize_root_url(args.base_url)])
    return [{"name": "compare-agentic", "cmd": cmd, "cwd": str(out_dir)}]


def run_steps(profile: str, steps: list[dict], out_dir: pathlib.Path, dry_run: bool) -> int:
    out_dir = out_dir.resolve()
    receipt = {
        "format": RECEIPT_FORMAT,
        "profile": profile,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dry_run": dry_run,
        "steps": [],
        "pass": True,
    }
    if dry_run:
        receipt["steps"] = steps
        print(json.dumps(receipt, indent=2))
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    for step in steps:
        t0 = time.monotonic()
        try:
            proc = subprocess.run(step["cmd"], cwd=step["cwd"], check=False)
            rc = proc.returncode
            err = None
        except OSError as exc:
            rc = 2
            err = str(exc)
            print(f"error: failed to run {step['name']}: {exc}", file=sys.stderr)
        elapsed = time.monotonic() - t0
        entry = {
            "name": step["name"],
            "cmd": step["cmd"],
            "rc": rc,
            "elapsed_s": round(elapsed, 3),
        }
        if err is not None:
            entry["error"] = err
        receipt["steps"].append(entry)
        if rc != 0:
            receipt["pass"] = False
            break
    (out_dir / f"{profile}-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return 0 if receipt["pass"] else (2 if receipt["steps"] and "error" in receipt["steps"][-1] else 1)


def cmd_env_check(args: argparse.Namespace) -> int:
    venv = args.venv
    teb = resolve_bin(None, "tool-eval-bench", venv)
    benchy = resolve_bin(None, "llama-benchy", venv)
    py = str(pathlib.Path(venv) / "bin" / "python3") if venv else sys.executable
    has_tiktoken = False
    if pathlib.Path(py).is_file() or shutil.which(py):
        proc = subprocess.run([py, "-c", "import tiktoken"], capture_output=True, check=False)
        has_tiktoken = proc.returncode == 0
    info = {
        "tool_eval_bench": teb,
        "llama_benchy": benchy,
        "tiktoken": has_tiktoken,
        "ok": bool(teb and benchy and has_tiktoken),
        "install_hint": RECOMMENDED_PIP,
    }
    print(json.dumps(info, indent=2))
    return 0 if info["ok"] else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("env-check", help="check tool-eval-bench, llama-benchy, and tiktoken")
    p.add_argument("--venv", help="optional virtualenv directory")

    p = sub.add_parser("spark-arena", help="run Spark Arena v2 llama-benchy sweep")
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tokenizer", help="local HF tokenizer directory or repo ID")
    p.add_argument("--pp", type=int, nargs="+", default=[2048])
    p.add_argument("--tg", type=int, nargs="+", default=[128])
    p.add_argument("--depths", type=int, nargs="+", default=[0, 8192, 32768, 100000])
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 4])
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--warm-100k", action="store_true",
                   help="also run prefix-cached 100K depth sweep")
    p.add_argument("--llama-benchy", help="explicit path to llama-benchy binary")
    p.add_argument("--venv", help="optional virtualenv directory")
    p.add_argument("--dry-run", action="store_true")

    p = sub.add_parser("agentic", help="run tool-eval-bench probe, scenarios, plugins, and card")
    p.add_argument("--base-url", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--mode", choices=("short", "standard", "hardmode"), default="hardmode")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--perf", action="store_true",
                   help="run throughput sweep inside tool-eval-bench (populates card Perf panel)")
    p.add_argument("--perf-preset", default="long",
                   help="tool-eval-bench --perf-preset value (default: long)")
    p.add_argument("--needle", action="store_true", help="run needle-in-a-haystack plugin")
    p.add_argument("--gsm8k", action="store_true", help="run GSM8K accuracy plugin")
    p.add_argument("--mmlu-pro", action="store_true", help="run MMLU-Pro clean accuracy plugin")
    p.add_argument("--ifeval", action="store_true", help="run IFEval prose/instruction plugin")
    p.add_argument("--limit", type=int, help="optional item limit for accuracy plugins")
    p.add_argument("--card", action="store_true", help="render PNG + SVG summary card")
    p.add_argument("--hardware", default="NVIDIA DGX Spark (GB10)")
    p.add_argument("--tool-eval-bench", help="explicit path to tool-eval-bench binary")
    p.add_argument("--venv", help="optional virtualenv directory")
    p.add_argument("--dry-run", action="store_true")

    p = sub.add_parser("compare-agentic", help="compare two tool-eval-bench runs")
    p.add_argument("--run-a", required=True)
    p.add_argument("--run-b", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--retest-diffs", action="store_true")
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--base-url", help="optional server URL for --retest-diffs")
    p.add_argument("--tool-eval-bench", help="explicit path to tool-eval-bench binary")
    p.add_argument("--venv", help="optional virtualenv directory")
    p.add_argument("--dry-run", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "env-check":
        return cmd_env_check(args)
    if args.cmd == "spark-arena":
        if (args.runs < 1 or any(x < 1 for x in args.pp) or any(x < 1 for x in args.tg)
                or any(x < 1 for x in args.concurrency) or any(x < 0 for x in args.depths)):
            print("error: pp/tg/concurrency/runs must be >= 1 and depths >= 0", file=sys.stderr)
            return 2
        benchy = resolve_bin(args.llama_benchy, "llama-benchy", args.venv)
        if not benchy and not args.dry_run:
            print(f"error: llama-benchy not found ({RECOMMENDED_PIP})", file=sys.stderr)
            return 2
        steps = build_spark_arena_commands(args, benchy or "llama-benchy")
        return run_steps("spark-arena", steps, pathlib.Path(args.out), args.dry_run)
    if args.cmd == "agentic":
        if args.trials < 1 or (args.limit is not None and args.limit < 1):
            print("error: --trials and --limit must be >= 1", file=sys.stderr)
            return 2
        teb = resolve_bin(args.tool_eval_bench, "tool-eval-bench", args.venv)
        if not teb and not args.dry_run:
            print(f"error: tool-eval-bench not found ({RECOMMENDED_PIP})", file=sys.stderr)
            return 2
        steps = build_agentic_commands(args, teb or "tool-eval-bench")
        return run_steps("agentic", steps, pathlib.Path(args.out), args.dry_run)
    if args.cmd == "compare-agentic":
        if args.trials < 1:
            print("error: --trials must be >= 1", file=sys.stderr)
            return 2
        teb = resolve_bin(args.tool_eval_bench, "tool-eval-bench", args.venv)
        if not teb and not args.dry_run:
            print(f"error: tool-eval-bench not found ({RECOMMENDED_PIP})", file=sys.stderr)
            return 2
        steps = build_compare_commands(args, teb or "tool-eval-bench")
        return run_steps("compare-agentic", steps, pathlib.Path(args.out), args.dry_run)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
