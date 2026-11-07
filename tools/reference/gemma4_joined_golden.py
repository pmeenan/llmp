#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice J2's golden (gemma4_joined_golden.sh summarize; prereg-j2.json).

    gemma4_joined_golden.py --work WORK --out JSON --engine IMAGE --geometries 1,2,...

From llamacpp_logits' rows of documents A and B (WORK/<model>-ub<U>.jsonl),
per model: the documents' IDs, the truth rows (n_ubatch 1) at the gate's
evaluation positions (96 + 27 i, i = 0..39, in each document: the last row of
a prompt of that many IDs scores the ID at that position), and each other
geometry's statistics against the truth over the same 80 rows, computed
exactly as the test computes the native arms'
(Gemma4EnvelopeServingGpu.JoinedPromptsScoreWithinLlamaCppAndLeakNothing):

  nll   |lp_X(target) - lp_T(target)|
  topk  max over the truth's top 16 of |lp_X(id) - lp_T(id)| (an ID outside
        a geometry's top 64 is skipped there; the native rows are whole)
  hard  argmax_X != argmax_T, not a near tie: a tie when each side's
        log-probability of the other's argmax is within NEAR_TIE of its own
        top 1 (an argmax outside the other's top 64 is never a tie)

summarized as mean and p99 (sorted, index round(0.99 (n - 1))) of nll and
topk and the hard count. The bounds are the largest of each statistic over
the geometries other than 1: the reference's own spread on the batch axis.

--set short (prereg-j2-short.json) does the same for the short prompts the
long set leaves out: positions 3 + 2 i, i = 0..39 (prompts of 3 to 81 IDs),
from WORK/doc-<A|B>-short.i32 (A's and B's first 96 IDs) and
WORK/<model>-short-ub<U>.jsonl, for Gemma4EnvelopeServingGpu's
JoinedShortPromptsScoreWithinLlamaCppAndLeakNothing.
"""
import argparse
import json
import pathlib
import struct

POSITIONS = [96 + 27 * i for i in range(40)]
SHORT_POSITIONS = [3 + 2 * i for i in range(40)]
NEAR_TIE = 0.5
TOPK = 16
CHECKPOINTS = {
    "gemma26": "unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf",
    "gemma31": "unsloth/gemma-4-31B-it-GGUF@c1ac76e99d5513b141e8adde7288b85c3f9c32ec/gemma-4-31B-it-UD-Q4_K_XL.gguf",
}


def quantile(values, q):
    values = sorted(values)
    i = int(round(q * (len(values) - 1)))
    return values[min(i, len(values) - 1)]


def rows_of(path):
    out = {}
    for line in path.read_text().splitlines():
        if line:
            r = json.loads(line)
            out[(r["document"], r["position"])] = r
    return out


def stats(truth, cand):
    nll, topk, hard = [], [], 0
    for key, t in truth.items():
        x = cand[key]
        assert x["target"] == t["target"], key
        tl = {i: lp for i, lp in t["top"]}
        xl = {i: lp for i, lp in x["top"]}
        nll.append(abs(x["target_logprob"] - t["target_logprob"]))
        topk.append(max(abs(xl[i] - tl[i]) for i, _ in t["top"][:TOPK] if i in xl))
        at, ax = t["top"][0][0], x["top"][0][0]
        if at != ax:
            tie = (ax in tl and tl[at] - tl[ax] <= NEAR_TIE and at in xl
                   and xl[ax] - xl[at] <= NEAR_TIE)
            hard += 0 if tie else 1
    return {"rows": len(nll), "mean_nll": sum(nll) / len(nll), "p99_nll": quantile(nll, 0.99),
            "mean_topk": sum(topk) / len(topk), "p99_topk": quantile(topk, 0.99), "hard": hard}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--geometries", required=True)
    parser.add_argument("--set", choices=("long", "short"), default="long")
    args = parser.parse_args()
    geometries = [int(g) for g in args.geometries.split(",")]
    assert geometries[0] == 1
    short = args.set == "short"
    suffix = "-short" if short else ""
    positions = SHORT_POSITIONS if short else POSITIONS
    docs = {}
    for d, name in enumerate(("A", "B")):
        raw = (args.work / f"doc-{name}{suffix}.i32").read_bytes()
        docs[name] = list(struct.unpack("<%di" % (len(raw) // 4), raw))
    models = {}
    for model, checkpoint in CHECKPOINTS.items():
        runs = {g: rows_of(args.work / f"{model}{suffix}-ub{g}.jsonl") for g in geometries}
        keys = [(d, p) for d in (0, 1) for p in positions]
        truth = {k: runs[1][k] for k in keys}
        envelope = {f"ub{g}": stats(truth, {k: runs[g][k] for k in keys}) for g in geometries[1:]}
        bounds = {s: max(e[s] for e in envelope.values())
                  for s in ("mean_nll", "p99_nll", "mean_topk", "p99_topk", "hard")}
        rows = {name: [{"position": p, "target": runs[1][(d, p)]["target"],
                        "target_logprob": runs[1][(d, p)]["target_logprob"],
                        "top": runs[1][(d, p)]["top"]} for p in positions]
                for d, name in enumerate(("A", "B"))}
        models[model] = {"checkpoint": checkpoint, "rows": rows, "envelope": envelope,
                         "bounds": bounds}
    doc = {
        "generator": ("tools/reference/gemma4_joined_golden.sh (tokenize, run-short, "
                      "summarize-short)" if short else
                      "tools/reference/gemma4_joined_golden.sh (tokenize, run, summarize)"),
        "engine": args.engine,
        "geometry": "llamacpp_logits, flash attention on, n_batch 2048, n_ubatch "
                    + ", ".join(map(str, geometries)) + "; float64 log-softmax; truth n_ubatch 1",
        "positions": positions, "near_tie": NEAR_TIE, "topk": TOPK,
        "documents": docs, "models": models,
    }
    args.out.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    for model, m in models.items():
        print(model, json.dumps(m["bounds"]))
        for g, e in m["envelope"].items():
            print(" ", g, json.dumps(e))


if __name__ == "__main__":
    main()
