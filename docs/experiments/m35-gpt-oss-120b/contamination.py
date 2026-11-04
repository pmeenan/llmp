#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Cross-request contamination checks for the C1-C12 greedy rule (README section 6).

Run against a llmp-runtime serving with at least 4 slots (F1's native.py
serve, gate.sh contamination):

    contamination.py --base URL --model NAME --ids IDS.i32 --out FILE

1. *Order.* Four distinct 1,024-ID prompts released together as C4, then the
   same four in another slot order (3, 1, 0, 2). Rows are independent when
   each prompt's 128 greedy tokens are identical in both orders.
2. *Same prompt.* One prompt four times at once: every row must be
   identical (the same arithmetic on the same inputs in one batch).
3. *Teacher-forced, solo against batched.* Each of the four prompts scored
   (prompt_logprobs, full vocabulary) alone, then all four at once; each
   prompt's mean |dNLL| between the two, beside the engine's own chunk-size
   variance (README section 4).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import threading

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "m35-qwen38-27b"))
import bench  # noqa: E402

GEN = 128
PROMPT = 1024


def together(fn, items):
    out = [None] * len(items)
    barrier = threading.Barrier(len(items))

    def one(i):
        barrier.wait()
        out[i] = fn(items[i])

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(items))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


def scores(base, model, ids):
    reply = bench.post(base, "/v1/completions",
                       {"model": model, "prompt": ids, "max_tokens": 0, "prompt_logprobs": 1})
    rows = reply["choices"][0]["prompt_logprobs"]
    return [-float(rows[p][str(ids[p])]["logprob"]) for p in range(1, len(ids))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--ids", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    args = p.parse_args()
    ids = bench.read_ids(args.ids)
    prompts = [ids[i * bench.STRIDE:i * bench.STRIDE + PROMPT] for i in range(4)]
    run = lambda pr: bench.complete("llmp", args.base, args.model, pr, GEN, probs=True)  # noqa: E731

    first = together(run, prompts)
    order = [3, 1, 0, 2]
    second = together(run, [prompts[i] for i in order])
    by_prompt = {order[k]: second[k] for k in range(4)}
    order_rows = [{"prompt": i, "identical": first[i]["tokens"] == by_prompt[i]["tokens"]}
                  for i in range(4)]

    same = together(run, [prompts[0]] * 4)
    same_identical = all(s["tokens"] == same[0]["tokens"] for s in same)

    solo = [scores(args.base, args.model, pr) for pr in prompts]
    batched = together(lambda pr: scores(args.base, args.model, pr), prompts)
    tf = []
    for i in range(4):
        d = [abs(a - b) for a, b in zip(solo[i], batched[i])]
        tf.append({"prompt": i, "mean_abs_nll_diff": sum(d) / len(d), "max_abs_nll_diff": max(d),
                   "identical": solo[i] == batched[i]})

    result = {"order": order_rows, "same_prompt_identical": same_identical,
              "same_prompt_rows_equal_to_first": [s["tokens"] == same[0]["tokens"] for s in same],
              "teacher_forced_solo_vs_batched": tf}
    print(json.dumps(result, indent=1))
    args.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
