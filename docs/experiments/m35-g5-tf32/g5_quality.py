#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""G5's quality measure: TF32 products against the exact-F32 forward, per role.

    g5_quality.py run --family F --runtime R --arm NAME --chunk C --out DIR
                      [--runtime-env NAME=VALUE ...]
    g5_quality.py verdict --prereg FILE --out DIR [--family F]

`run` serves one arm (one fresh runtime, the family's K1 configuration at
prefill chunk C) and teacher-forces K1's long passage (corpus index 100003,
at most the family's target tokens; tools/k1_quality.py), writing every
target's log-probability to DIR/arms/<family>-<arm>.json. The first arm of a
family fits the passage in a runtime of its own and saves it; every arm then
scores that text in a fresh runtime with no earlier request, and must score
the same target IDs. (G5's reference arms predate that split and fitted in
their own process: prereg-reference-addendum.json.)

`verdict` applies the pre-registration (prereg.json, written before any arm
ran): the exact arm's own draw spread across prefill chunks bounds each TF32
arm's distance from the exact arm at the production chunk (AGENTS.md rule
11: quality against an independent truth within that truth's own variance).
Exit 0 when every arm judged passes, 1 when one fails, 2 on missing input.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import pathlib
import sys

sys.dont_write_bytecode = True
TOOLS = pathlib.Path(__file__).resolve().parents[3] / "tools"
sys.path.insert(0, str(TOOLS))
import k1_quality as k1  # noqa: E402


def family_at(name: str, chunk: int) -> k1.Family:
    base = k1.FAMILIES[name]
    toml = base.models_toml
    if "prefill_chunk = 4096" not in toml:
        raise SystemExit(f"{name}: the K1 configuration has no prefill_chunk = 4096 to replace")
    return dataclasses.replace(base, models_toml=toml.replace("prefill_chunk = 4096",
                                                              f"prefill_chunk = {chunk}"))


def arm_file(out: pathlib.Path, family: str, arm: str) -> pathlib.Path:
    return out / "arms" / f"{family}-{arm}.json"


def fit(family: k1.Family, runtime: pathlib.Path, share: pathlib.Path, corpus: str,
        out: pathlib.Path, port: int, env: dict[str, str]) -> str:
    """K1's passage for the family, sized by a runtime of its own."""
    run_dir = k1.fresh_run_dir(out, f"{family.name}-fit")
    config = run_dir / "node.toml"
    config.write_text(k1.make_config(family, "f16", share, run_dir / "data", port))
    service = k1.Service(runtime, config, run_dir, port, env)
    try:
        service.wait_ready(900.0)
        prefix = k1.prompt_tokens(port, family.model, family.prefix) if family.prefix else 1
        return k1.fit_passage(port, family, corpus, prefix)
    finally:
        service.stop()


def cmd_run(args: argparse.Namespace) -> int:
    out = pathlib.Path(args.out).resolve()
    (out / "arms").mkdir(parents=True, exist_ok=True)
    family = family_at(args.family, args.chunk)
    family = dataclasses.replace(family, name=f"{args.family}-{args.arm}")
    env = k1.parse_runtime_env(args.runtime_env)
    passage_file = out / f"passage-{args.family}.txt"
    corpus = k1.load_corpus(pathlib.Path(args.corpus).expanduser())
    runtime = pathlib.Path(args.runtime).resolve()
    share = pathlib.Path(args.share).expanduser()
    if not passage_file.exists():
        # Fitted in a process of its own: an arm scores in a fresh runtime
        # with no earlier request (DeepSeek V4 scores differently after
        # earlier prefills in the same process; prereg-reference-addendum.json).
        passage_file.write_text(fit(family, runtime, share, corpus, out, args.port, env))
    text = passage_file.read_text()
    echoed: list[list[int]] = []
    post_json = k1.post_json

    def echo_tokens(port: int, path: str, body: dict) -> dict:
        if "prompt_logprobs" not in body:
            return post_json(port, path, body)
        # The prompt's every token ID (the unscored first included), for a
        # reference that scores the same tokens; echo changes no score.
        response = post_json(port, path, dict(body, echo=True, logprobs=0))
        tokens = (response["choices"][0].get("logprobs") or {}).get("tokens") or []
        echoed.append([int(str(t).removeprefix("token_id:")) for t in tokens])
        return response

    k1.post_json = echo_tokens
    record = k1.evaluate_arm(family, "f16", runtime, share, corpus, out, args.port, env, 900.0,
                             False, text)
    k1.post_json = post_json
    record.pop("passage", None)
    if echoed:
        record["ids"] = echoed[-1]
    record.update({"format": "llmp-g5-quality/1", "family": args.family, "arm": args.arm,
                   "chunk": args.chunk, "runtime": str(runtime),
                   "runtime_sha256": k1.sha256_file(runtime), "runtime_env": env,
                   "facts": k1.host_facts()})
    arm_file(out, args.family, args.arm).write_text(json.dumps(record) + "\n")
    summary = {k: record.get(k) for k in ("error", "tokens", "overall_nll", "late_nll",
                                          "ids_sha256", "prompt_sha256")}
    print(json.dumps({"arm": f"{args.family}-{args.arm}", **summary}), flush=True)
    return 1 if record.get("error") else 0


def mean_abs(a: list[float], b: list[float]) -> float:
    return sum(abs(x - y) for x, y in zip(a, b, strict=True)) / len(a)


def late(scores: list[float], tokens: int) -> float:
    tail = scores[-tokens:]
    return -sum(tail) / len(tail)


def judge(prereg: dict, out: pathlib.Path, family: str) -> dict:
    rule = prereg["rule"]
    spec = prereg["families"][family]
    arms: dict[str, dict] = {}
    candidates = {c["arm"]: c.get("reference", spec["reference"]) for c in spec["candidates"]}
    for name in dict.fromkeys([spec["reference"], *spec["draws"], *candidates.values(),
                               *candidates]):
        path = arm_file(out, family, name)
        if not path.exists():
            raise FileNotFoundError(path)
        record = json.loads(path.read_text())
        if record.get("error"):
            raise ValueError(f"{path}: {record['error']}")
        arms[name] = record
    ref = arms[spec["reference"]]
    for name, record in arms.items():
        if record["ids_sha256"] != ref["ids_sha256"] or record["prompt_sha256"] != ref["prompt_sha256"]:
            raise ValueError(f"{family}-{name} scored other targets than the reference")
    late_tokens = rule["late_tokens"]

    def stats(record: dict, base: dict = ref) -> dict:
        s = record["scores"]
        return {"mean_abs_dnll": mean_abs(s, base["scores"]),
                "nll_delta": record["overall_nll"] - base["overall_nll"],
                "late_nll_delta": late(s, late_tokens) - late(base["scores"], late_tokens)}

    draws = {name: stats(arms[name]) for name in spec["draws"]}
    bound = {"mean_abs_dnll": max(d["mean_abs_dnll"] for d in draws.values()),
             "nll_delta": max(abs(d["nll_delta"]) for d in draws.values()),
             "late_nll_delta": max(abs(d["late_nll_delta"]) for d in draws.values())}
    result = {"family": family, "tokens": ref["tokens"], "reference_nll": ref["overall_nll"],
              "draws": draws, "bound": bound, "candidates": {}}
    for name, base in candidates.items():
        got = stats(arms[name], arms[base])
        passed = all(got[k] <= bound[k] for k in bound)
        result["candidates"][name] = {**got, "reference": base,
                                      "verdict": "PASS" if passed else "FAIL"}
    return result


def cmd_verdict(args: argparse.Namespace) -> int:
    prereg = json.loads(pathlib.Path(args.prereg).read_text())
    out = pathlib.Path(args.out).resolve()
    families = [args.family] if args.family else list(prereg["families"])
    results = []
    try:
        for family in families:
            results.append(judge(prereg, out, family))
    except (FileNotFoundError, ValueError) as e:
        print(f"verdict: {e}", file=sys.stderr)
        return 2
    print(json.dumps({"prereg_sha256": hashlib.sha256(
        pathlib.Path(args.prereg).read_bytes()).hexdigest(), "results": results}, indent=1))
    failed = any(c["verdict"] != "PASS" for r in results for c in r["candidates"].values())
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--family", required=True, choices=sorted(k1.FAMILIES))
    run.add_argument("--runtime", required=True)
    run.add_argument("--arm", required=True)
    run.add_argument("--chunk", type=int, required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--runtime-env", action="append", default=[])
    run.add_argument("--share", default=k1.DEFAULT_SHARE)
    run.add_argument("--corpus", default=k1.DEFAULT_CORPUS)
    run.add_argument("--port", type=int, default=k1.PORT)
    run.set_defaults(func=cmd_run)
    verdict = sub.add_parser("verdict")
    verdict.add_argument("--prereg", required=True)
    verdict.add_argument("--out", required=True)
    verdict.add_argument("--family")
    verdict.set_defaults(func=cmd_verdict)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
