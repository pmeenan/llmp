#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Output equivalence for the M6 acceptance harness (docs/retention-policy.md
"Correctness gates"; measurements: docs/experiments/m6-acceptance/equivalence.md).

Two schedules of the frozen trace (resident, spilled and restored, recomputed,
reloaded whole) are equivalent when each one's output is as close to the same
independent truth as the declared bounds allow; no schedule is judged by its
agreement with another. Two invariants compare runs with each other: a repeat
at a fixed composition, and the same request with another model sent other
content. llmp-runtime's log-probabilities are not bit-reproducible, so what is
exact in them is the prompt, the reuse and the greedy tokens up to a near tie;
the log-probabilities must stay within the measured repeat floor.

    m6_equivalence.py capture --base URL --trace trace.json --token-arrays F
                              --tokenizer tokenizer.json --send fp16:A1,exl3:B,fp16:R
                              --model fp16=NAME --model exl3=NAME --label L --out CAP.json
    m6_equivalence.py prompts --token-arrays F --key fp16 --out PROMPTS.json CAP...
    m6_equivalence.py judge   --token-arrays F --key fp16 --prompts PROMPTS.json
                              --truth DUMP.jsonl --bounds BOUNDS.json [--out REPORT.json] CAP...
    m6_equivalence.py floor   [--out REPORT.json] CAP...
    m6_equivalence.py repeat  --bounds BOUNDS.json --request fp16:R CAP CAP...

`capture` sends the frozen trace's messages to a running llmp-runtime's chat route
(the route that reuses state; literal completions always recompute), greedy at
the trace's caps, and records each response's token IDs and the top 20
log-probabilities its own decode computed. Token IDs come from the response's
token bytes through the model's tokenizer.json. `B2` is B with its incidents in
reverse order: other content for the leak invariant. `prompts` writes the teacher-forced documents (prompt +
output, one per distinct output) that an independent engine then scores with
tools/reference/logits.py or logits_exl3.py: the truth. `judge` pairs each
captured output with the truth's rows at the same positions of the same history
and applies the bounds declared for that request (requests without bounds, such
as the untimed history, are not judged). `floor` reports the spread between
repeats of each request without judging it. `repeat` is the invariant check.

Exit status: 0 it holds, 1 it does not, 2 the inputs are refused.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import itertools
import json
import math
import pathlib
import sys
import urllib.parse
from typing import Sequence

sys.dont_write_bytecode = True
_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE / "reference"))

import logits  # noqa: E402
import m6_trace  # noqa: E402

CAPTURE_FORMAT = "llmp-m6-capture/1"
BOUNDS_FORMAT = "llmp-m6-equivalence-bounds/1"
REPORT_FORMAT = "llmp-m6-equivalence/1"
TOP_K = 20
BOUNDS = ("max_mean_kld_nats", "max_position_kld_nats", "max_mean_abs_nll_diff",
          "max_hard_mismatches")
REPEAT_BOUNDS = ("max_position_kld_nats", "max_tie_nats")


class Refused(Exception):
    """The inputs cannot be compared (exit 2)."""


def cap_for(request: str) -> int:
    return m6_trace.CAPS["B" if request.startswith("B") else "A"]


# ------------------------------------------------------------------ capture


def token_table(tokenizer: dict) -> dict[bytes, int]:
    """A byte-level BPE tokenizer.json's token bytes -> IDs."""
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    decode = {chr(b): b for b in printable}
    decode |= {chr(256 + n): b for n, b in
               enumerate(b for b in range(256) if b not in set(printable))}
    table: dict[bytes, int] = {}

    def insert(token: bytes, ident: int) -> None:
        if table.setdefault(token, ident) != ident:
            raise Refused(f"the tokenizer's IDs {table[token]} and {ident} have the same bytes")

    for text, ident in tokenizer["model"]["vocab"].items():
        insert(bytes(decode[c] for c in text), ident)
    for added in tokenizer.get("added_tokens", []):
        insert(added["content"].encode(), added["id"])
    if len(set(table.values())) != len(table):
        raise Refused("the tokenizer's token bytes do not name its IDs one to one")
    return table


def parse_completion(body: dict, table: dict[bytes, int]) -> dict:
    """One chat response's output IDs, per-token rows and reused-token count."""
    def ident(entry: dict) -> int:
        found = table.get(bytes(entry["bytes"]))
        if found is None:
            raise Refused(f"no token has the bytes {entry['bytes']}")
        return found

    choice = body["choices"][0]
    output, rows = [], []
    for token in choice["logprobs"]["content"]:
        output.append(ident(token))
        ranked = sorted(([ident(t), float(t["logprob"])] for t in token["top_logprobs"]),
                        key=lambda t: (-t[1], t[0]))
        rows.append({"logprob": float(token["logprob"]), "top": ranked})
    usage = body["usage"]
    details = usage.get("prompt_tokens_details") or {}
    return {"output": output, "rows": rows, "finish": choice.get("finish_reason"),
            "prompt_tokens": int(usage["prompt_tokens"]),
            "cached_tokens": int(details.get("cached_tokens") or 0)}


def parse_send(text: str) -> list[tuple[str, str]]:
    out = []
    for item in text.split(","):
        key, _, request = item.partition(":")
        if not key or not request:
            raise Refused(f"--send wants KEY:REQUEST items, not {item!r}")
        out.append((key, request))
    return out


def trace_messages(record: dict) -> dict[str, list[dict]]:
    """The frozen requests' messages, and B2."""
    out = m6_trace.messages(m6_trace.check_record(record))
    system, user = out["B"]
    head, _, rest = user["content"].partition("\n")
    incidents, _, ask = rest.partition("\n\n")
    reordered = "\n".join(reversed(incidents.split("\n")))
    out["B2"] = [system, {"role": "user", "content": f"{head}\n{reordered}\n\n{ask}"}]
    return out


def post_completion(base: str, body: dict, timeout: float) -> dict:
    url = urllib.parse.urlsplit(base)
    conn = http.client.HTTPConnection(url.hostname, url.port or 80, timeout=timeout)
    try:
        conn.request("POST", url.path.rstrip("/") + "/v1/chat/completions", json.dumps(body),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        raw = response.read()
    finally:
        conn.close()
    if response.status != 200:
        raise Refused(f"HTTP {response.status}: {raw[:400]!r}")
    return json.loads(raw)


def capture(messages: dict, arrays: dict, table: dict[bytes, int],
            send: Sequence[tuple[str, str]], models: dict[str, str], label: str, post) -> dict:
    requests = []
    for key, name in send:
        if key not in models:
            raise Refused(f"no --model {key}=NAME")
        cap = cap_for(name)
        got = parse_completion(post({
            "model": models[key], "messages": messages[name], "max_tokens": cap, "temperature": 0,
            "seed": m6_trace.SEED, "logprobs": True, "top_logprobs": TOP_K}), table)
        if len(got["output"]) != cap:
            raise Refused(f"{key}:{name} returned {len(got['output'])} tokens, not its cap {cap}")
        ids = arrays[key].get(name)
        if ids is not None and got["prompt_tokens"] != len(ids):
            raise Refused(f"{key}:{name} rendered to {got['prompt_tokens']} tokens; the trace "
                          f"pins {len(ids)}")
        digest = (m6_trace.ids_sha256(ids) if ids is not None else
                  hashlib.sha256(m6_trace.canonical(messages[name])).hexdigest())
        requests.append({"key": key, "request": name, "prompt_sha256": digest, **got})
    return {"format": CAPTURE_FORMAT, "label": label, "requests": requests}


def load_capture(path: str | pathlib.Path) -> dict:
    data = json.loads(pathlib.Path(path).read_text())
    if not isinstance(data, dict) or data.get("format") != CAPTURE_FORMAT:
        raise Refused(f"{path}: not {CAPTURE_FORMAT}")
    if not data.get("requests"):
        raise Refused(f"{path}: no requests")
    for r in data["requests"]:
        if not r["output"] or len(r["output"]) != len(r["rows"]):
            raise Refused(f"{path}: {r['request']} has {len(r['rows'])} rows for "
                          f"{len(r['output'])} tokens")
        for row in r["rows"]:
            values = [row["logprob"], *(lp for _, lp in row["top"])]
            if not row["top"] or not all(math.isfinite(v) for v in values):
                raise Refused(f"{path}: {r['request']} has a missing or non-finite score")
    return data


# ------------------------------------------------------------------ truth


def document_id(prompt_sha256: str, output: Sequence[int]) -> str:
    return f"{prompt_sha256}:{m6_trace.ids_sha256(output)}"


def documents(captures: Sequence[dict], arrays: dict, key: str) -> list[tuple[str, list[int]]]:
    """One teacher-forced document (prompt + output) per distinct output of `key`'s requests.
    Requests the token arrays do not have, such as the leak check's B2, are skipped."""
    out: dict[str, list[int]] = {}
    for cap in captures:
        for r in cap["requests"]:
            if r["key"] != key or r["request"] not in arrays[key]:
                continue
            prompt = arrays[key][r["request"]]
            if m6_trace.ids_sha256(prompt) != r["prompt_sha256"]:
                raise Refused(f"{cap['label']}: {key}:{r['request']} was not sent these token arrays")
            out.setdefault(document_id(r["prompt_sha256"], r["output"]), [*prompt, *r["output"]])
    if not out:
        raise Refused(f"no captured request of {key!r}")
    return sorted(out.items())


def judge_output(request: dict, truth_rows: Sequence[dict], near_tie: float) -> dict:
    """One output's distance from the truth's rows at the same positions."""
    klds, diffs = [], []
    agree = hard = 0
    for token, row, truth in zip(request["output"], request["rows"], truth_rows, strict=True):
        if truth["target"] != token:
            raise Refused(f"the truth scored token {truth['target']} where the output has {token}")
        kld, _ = logits.position_kld(truth["top"], row["top"])
        klds.append(kld)
        diffs.append(abs(-row["logprob"] - truth["nll"]))
        if token == truth["argmax"]:
            agree += 1
        elif truth["top"][0][1] + truth["nll"] > near_tie:
            hard += 1
    n = len(klds)
    return {"positions": n, "mean_kld_nats": math.fsum(klds) / n,
            "p99_kld_nats": logits.percentile(klds, 99), "max_position_kld_nats": max(klds),
            "mean_abs_nll_diff": math.fsum(diffs) / n, "max_abs_nll_diff": max(diffs),
            "top1_agreement": agree / n, "hard_mismatches": hard}


def _check_limits(path, where: str, value, names: Sequence[str]) -> None:
    if not isinstance(value, dict) or set(value) != set(names):
        raise Refused(f"{path}: {where} needs exactly {sorted(names)}")
    for name in names:
        v = value[name]
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v < 0:
            raise Refused(f"{path}: {where}.{name} must be a finite nonnegative number")


def load_bounds(path: str | pathlib.Path, key: str) -> dict:
    data = json.loads(pathlib.Path(path).read_text())
    if not isinstance(data, dict) or data.get("format") != BOUNDS_FORMAT:
        raise Refused(f"{path}: not {BOUNDS_FORMAT}")
    bounds = data.get("models", {}).get(key)
    if not isinstance(bounds, dict):
        raise Refused(f"{path}: no bounds for {key!r}")
    expected = {"engine", "checkpoint", "near_tie", "repeat", "requests"}
    if set(bounds) != expected:
        raise Refused(f"{path}: {key!r} needs exactly {sorted(expected)}")
    _check_limits(path, key, {"near_tie": bounds["near_tie"]}, ("near_tie",))
    _check_limits(path, f"{key}.repeat", bounds["repeat"], REPEAT_BOUNDS)
    if not isinstance(bounds["requests"], dict) or not bounds["requests"]:
        raise Refused(f"{path}: {key!r} declares no requests")
    for name, limits in bounds["requests"].items():
        _check_limits(path, f"{key}.{name}", limits, BOUNDS)
    return bounds


def judge(captures: Sequence[dict], arrays: dict, key: str, prompts_path: str, truth_path: str,
          bounds: dict) -> dict:
    prompts, prompts_sha = logits.load_prompts(prompts_path)
    truth = logits.Dump(str(truth_path))
    header = truth.header
    if header.get("prompts_sha256") != prompts_sha:
        raise Refused(f"{truth_path} scored another prompts file than {prompts_path}")
    for field in ("engine", "checkpoint"):
        if header.get(field) != bounds[field]:
            raise Refused(f"{truth_path}: truth {field} {header.get(field)!r}; the bounds are "
                          f"declared against {bounds[field]!r}")
    index = {doc["id"]: (d, doc["ids"]) for d, doc in enumerate(prompts["documents"])}
    declared = [{**cap, "requests": [r for r in cap["requests"]
                                     if r["key"] == key and r["request"] in bounds["requests"]]}
                for cap in captures]
    names = {r["request"] for cap in declared for r in cap["requests"]}
    if not names:
        raise Refused(f"no captured {key} request has declared bounds")
    if missing := sorted(names - set(arrays[key])):
        raise Refused(f"the token arrays have no {key} {missing}")
    for name, ids in documents(declared, arrays, key):
        if name not in index or index[name][1] != ids:
            raise Refused(f"{prompts_path} has no document for output {name}")
    outputs = []
    for cap in declared:
        for r in cap["requests"]:
            limits = bounds["requests"][r["request"]]
            d, ids = index[document_id(r["prompt_sha256"], r["output"])]
            rows = []
            for p in range(r["prompt_tokens"], len(ids)):
                row = truth.rows.get((d, p))
                if row is None:
                    raise Refused(f"{truth_path}: no row for document {d} position {p}")
                rows.append(row)
            m = judge_output(r, rows, bounds["near_tie"])
            values = {"max_mean_kld_nats": m["mean_kld_nats"],
                      "max_position_kld_nats": m["max_position_kld_nats"],
                      "max_mean_abs_nll_diff": m["mean_abs_nll_diff"],
                      "max_hard_mismatches": m["hard_mismatches"]}
            exceeded = sorted(b for b, v in values.items() if v > limits[b])
            outputs.append({"label": cap["label"], "request": r["request"],
                            "output_sha256": m6_trace.ids_sha256(r["output"]),
                            "cached_tokens": r["cached_tokens"], **m, "exceeded": exceeded})
    return {"format": REPORT_FORMAT, "key": key, "bounds": bounds,
            "equivalent": not any(o["exceeded"] for o in outputs), "outputs": outputs}


# ------------------------------------------------------- floor and invariants


def _pair_spread(a: dict, b: dict) -> dict:
    """Two responses to one request, over their common history: every position up
    to and including the first one where their tokens differ."""
    first = next((i for i, (x, y) in enumerate(zip(a["output"], b["output"])) if x != y), None)
    n = len(a["output"]) if first is None else first + 1
    klds, diffs = [], []
    missing = 0
    for x, y in zip(a["rows"][:n], b["rows"][:n]):
        klds.append(max(logits.position_kld(x["top"], y["top"])[0],
                        logits.position_kld(y["top"], x["top"])[0]))
        for mine, other in ((x, y), (y, x)):
            ident, lp = mine["top"][0]
            theirs = dict((i, v) for i, v in other["top"]).get(ident)
            if theirs is None:
                missing += 1
            else:
                diffs.append(abs(lp - theirs))
    return {"first_divergence": first, "compared_positions": n,
            "identical": first is None and a["rows"] == b["rows"],
            "mean_kld_nats": math.fsum(klds) / n, "max_position_kld_nats": max(klds),
            # null: some run's top token is outside the other's top K (unbounded).
            "max_abs_top1_logprob_diff": None if missing else max(diffs),
            "top1_missing": missing}


def floor(captures: Sequence[dict]) -> dict:
    """Per (label, key, request): the spread over every pair of its repeats."""
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for cap in captures:
        for r in cap["requests"]:
            groups.setdefault((cap["label"], r["key"], r["request"]), []).append(r)
    out = []
    for (label, key, name), runs in sorted(groups.items()):
        if len({r["prompt_sha256"] for r in runs}) != 1:
            raise Refused(f"{label}: {key}:{name} was sent different prompts")
        pairs = [_pair_spread(a, b) for a, b in itertools.combinations(runs, 2)]
        entry = {"label": label, "key": key, "request": name, "runs": len(runs),
                 "cached_tokens": sorted({r["cached_tokens"] for r in runs}),
                 "distinct_outputs": len({tuple(r["output"]) for r in runs}), "pairs": len(pairs)}
        if pairs:
            entry |= {
                "identical_pairs": sum(p["identical"] for p in pairs),
                "diverged_pairs": sum(p["first_divergence"] is not None for p in pairs),
                "max_mean_kld_nats": max(p["mean_kld_nats"] for p in pairs),
                "max_position_kld_nats": max(p["max_position_kld_nats"] for p in pairs),
                "top1_missing": sum(p["top1_missing"] for p in pairs),
                "max_abs_top1_logprob_diff": (
                    None if any(p["top1_missing"] for p in pairs)
                    else max(p["max_abs_top1_logprob_diff"] for p in pairs))}
        out.append(entry)
    return {"format": REPORT_FORMAT, "floor": out}


def repeat(captures: Sequence[dict], key: str, name: str, bounds: dict) -> list[str]:
    """What breaks the invariant that every capture's `key:name` is a repeat of one response."""
    limits = bounds["repeat"]
    if len(captures) < 2:
        raise Refused("an invariant needs at least two captures")
    found = []
    for cap in captures:
        matches = [r for r in cap["requests"] if (r["key"], r["request"]) == (key, name)]
        if len(matches) != 1:
            raise Refused(f"{cap['label']}: {len(matches)} requests named {key}:{name}")
        found.append((cap["label"], matches[0]))
    if len({len(r["output"]) for _, r in found}) != 1:
        raise Refused(f"{key}:{name} has outputs of different lengths")
    problems = []
    for (first_label, first), (label, r) in itertools.combinations(found, 2):
        for field in ("prompt_sha256", "cached_tokens"):
            if r[field] != first[field]:
                problems.append(f"{label}: {key}:{name} {field} differs from {first_label}")
        if r["prompt_sha256"] != first["prompt_sha256"]:
            continue
        spread = _pair_spread(first, r)
        if spread["max_position_kld_nats"] > limits["max_position_kld_nats"]:
            problems.append(f"{label}: {key}:{name} is {spread['max_position_kld_nats']:.3g} nats "
                            f"(position KL) from {first_label}, over the repeat floor")
        at = spread["first_divergence"]
        if at is not None:
            gap = max(_gap(first, r, at), _gap(r, first, at))
            if gap > limits["max_tie_nats"]:
                problems.append(f"{label}: {key}:{name} emits another token than {first_label} at "
                                f"position {at}, and it is no near tie ({gap:.3g} nats)")
    return problems


def _gap(mine: dict, theirs: dict, at: int) -> float:
    """How far below `mine`'s own token `mine` scored the token `theirs` emitted."""
    row = mine["rows"][at]
    scores = dict((i, lp) for i, lp in row["top"])
    return row["logprob"] - scores.get(theirs["output"][at], -math.inf)


# ------------------------------------------------------------------ CLI


def _emit(report: dict, out: str | None) -> None:
    text = json.dumps(report, indent=1) + "\n"
    if out:
        pathlib.Path(out).write_text(text)
    else:
        sys.stdout.write(text)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--base", required=True)
    c.add_argument("--trace", required=True)
    c.add_argument("--token-arrays", required=True)
    c.add_argument("--tokenizer", required=True)
    c.add_argument("--send", required=True)
    c.add_argument("--model", action="append", required=True, help="KEY=configured model name")
    c.add_argument("--label", required=True, help="the schedule's name")
    c.add_argument("--timeout", type=float, default=300)
    c.add_argument("--out", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--token-arrays", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("captures", nargs="+")
    j = sub.add_parser("judge")
    j.add_argument("--token-arrays", required=True)
    j.add_argument("--key", required=True)
    j.add_argument("--prompts", required=True)
    j.add_argument("--truth", required=True)
    j.add_argument("--bounds", required=True)
    j.add_argument("--out")
    j.add_argument("captures", nargs="+")
    f = sub.add_parser("floor")
    f.add_argument("--out")
    f.add_argument("captures", nargs="+")
    e = sub.add_parser("repeat")
    e.add_argument("--bounds", required=True)
    e.add_argument("--request", required=True, help="KEY:REQUEST")
    e.add_argument("captures", nargs="+")
    args = parser.parse_args(argv)

    def arrays() -> dict:
        return json.loads(pathlib.Path(args.token_arrays).read_text())

    try:
        if args.command == "capture":
            models = dict(m.split("=", 1) for m in args.model)
            _emit(capture(trace_messages(json.loads(pathlib.Path(args.trace).read_text())),
                          arrays(),
                          token_table(json.loads(pathlib.Path(args.tokenizer).read_text())),
                          parse_send(args.send), models, args.label,
                          lambda body: post_completion(args.base, body, args.timeout)), args.out)
            return 0
        captures = [load_capture(path) for path in args.captures]
        if args.command == "prompts":
            logits.write_prompts(args.out, documents(captures, arrays(), args.key),
                                 "m6_equivalence.py: prompt + captured output")
            return 0
        if args.command == "floor":
            _emit(floor(captures), args.out)
            return 0
        if args.command == "repeat":
            ((key, name),) = parse_send(args.request)
            problems = repeat(captures, key, name, load_bounds(args.bounds, key))
            for problem in problems:
                print(problem)
            return 1 if problems else 0
        report = judge(captures, arrays(), args.key, args.prompts, args.truth,
                       load_bounds(args.bounds, args.key))
        _emit(report, args.out)
        return 0 if report["equivalent"] else 1
    except (Refused, logits.Refused, OSError, KeyError, ValueError) as error:
        print(f"m6_equivalence.py {args.command}: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
