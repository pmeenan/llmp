#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""The C12 greedy break at 12 slots (README.md section 6): is request 5's parting at step 24 a leak
between slots or the batch's arithmetic?

    contamination12.py --base URL --model NAME --ids IDS.i32 --out FILE

Run against llmp-runtime with 12 slots (gate.sh contamination12). The twelve prompts are bench.py
batch's (the first twelve windows of 1,024 IDs); request 5 is the one that parts.
1. Request 5 alone (128 greedy tokens, top-5 log probabilities each step), then in the twelve
   together in three slot orders (as given, reversed, rotated by 5): its tokens in each, and at the
   parting step the candidates and their log probabilities solo and batched.
2. Prompt 5 twelve times at once: all rows must be identical.
3. The row count alone: prompt 5 N times at once for N = 2..12, where it parts and its top-1 log
   probability at step 24.
4. Teacher-forced, solo against batched: prompt 5 plus its first 40 solo tokens, scored alone and
   in the twelve (each of the others plus its own first 40 solo tokens), per position |dNLL|; the
   first position over 0.5 nats is reported.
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

PROMPT, GEN, WHO, TF = 1024, 128, 5, 40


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


def generate(base, model, ids):
    reply = bench.post(base, "/v1/completions", {
        "model": model, "prompt": ids, "max_tokens": GEN, "temperature": 0, "logprobs": 5,
        "return_tokens_as_token_ids": True})
    lp = reply["choices"][0]["logprobs"]
    return {"tokens": [int(t.removeprefix("token_id:")) for t in lp["tokens"]],
            "top": [{k: round(v, 4) for k, v in step.items()} for step in lp["top_logprobs"]]}


def scores(base, model, ids):
    reply = bench.post(base, "/v1/completions",
                       {"model": model, "prompt": ids, "max_tokens": 0, "prompt_logprobs": 1})
    rows = reply["choices"][0]["prompt_logprobs"]
    return [-float(rows[p][str(ids[p])]["logprob"]) for p in range(1, len(ids))]


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--ids", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    args = p.parse_args()
    ids = bench.read_ids(args.ids)
    prompts = [ids[i * bench.STRIDE:i * bench.STRIDE + PROMPT] for i in range(12)]
    run = lambda pr: generate(args.base, args.model, pr)  # noqa: E731
    solo = [run(pr) for pr in prompts]
    result = {"solo_tokens_5_first_32": solo[WHO]["tokens"][:32]}

    others = [i for i in range(12) if i != WHO]
    orders = {"as_given": list(range(12)), "reversed": list(range(11, -1, -1)),
              "rotated_5": [(i + 5) % 12 for i in range(12)],
              "request_5_in_slot_0": [WHO] + others,
              "request_5_in_slot_11": others + [WHO]}
    runs = {}
    for name, order in orders.items():
        got = together(run, [prompts[i] for i in order])
        runs[name] = {order[k]: got[k] for k in range(12)}
    rows = []
    for name, by_prompt in runs.items():
        part = {i: first_difference(by_prompt[i]["tokens"], solo[i]["tokens"]) for i in range(12)}
        rows.append({"order": name, "parts_at": part,
                     "request_5_tokens_equal_to_as_given":
                         by_prompt[WHO]["tokens"] == runs["as_given"][WHO]["tokens"]})
    result["twelve_together"] = rows
    at = first_difference(runs["as_given"][WHO]["tokens"], solo[WHO]["tokens"])
    result["request_5_parting_step"] = at
    if at is not None:
        result["solo_top5_at_step"] = solo[WHO]["top"][at]
        result["batched_top5_at_step"] = {n: runs[n][WHO]["top"][at] for n in runs}
        result["solo_top5_before"] = solo[WHO]["top"][max(0, at - 1)]
    # Content against count: request 5 beside eleven copies of one unrelated prompt (prompt 0),
    # and beside eleven copies of itself, at the same count of twelve.
    beside = {}
    for name, filler in (("beside_11_copies_of_prompt_0", 0), ("beside_11_copies_of_itself", WHO)):
        got = together(run, [prompts[WHO]] + [prompts[filler]] * 11)
        beside[name] = {"parts_at": first_difference(got[0]["tokens"], solo[WHO]["tokens"]),
                        "top5_at_24": got[0]["top"][24]}
    result["content_against_count_at_12"] = beside
    # Onset with the real prompts: the first N (request 5 among them), N = 6..12.
    onset = {}
    for n in range(WHO + 1, 13):
        got = together(run, prompts[:n])
        onset[n] = {"request_5_parts_at": first_difference(got[WHO]["tokens"], solo[WHO]["tokens"]),
                    "request_5_top5_at_24": got[WHO]["top"][24]}
    result["onset_real_prompts_request_5"] = onset
    result["solo_tokens_all_first_40"] = {i: solo[i]["tokens"][:40] for i in range(12)}
    same = together(run, [prompts[WHO]] * 12)
    result["same_prompt_x12_identical"] = all(s["tokens"] == same[0]["tokens"] for s in same)
    result["same_prompt_x12_equal_to_solo"] = [s["tokens"] == solo[WHO]["tokens"] for s in same]

    # The row count alone: prompt 5 N times at once, N = 2..12, against its solo run.
    sweep = {}
    for n in range(2, 13):
        got = together(run, [prompts[WHO]] * n)
        at_n = first_difference(got[0]["tokens"], solo[WHO]["tokens"])
        sweep[n] = {"rows_identical": all(g["tokens"] == got[0]["tokens"] for g in got),
                    "parts_at": at_n,
                    "top1_logprob_at_24": max(got[0]["top"][24].values()),
                    "solo_top1_logprob_at_24": max(solo[WHO]["top"][24].values())}
    result["row_count_sweep_prompt_5"] = sweep

    seqs = [prompts[i] + solo[i]["tokens"][:TF] for i in range(12)]
    alone = scores(args.base, args.model, seqs[WHO])
    batched = together(lambda s: scores(args.base, args.model, s), seqs)[WHO]
    delta = [abs(a - b) for a, b in zip(alone, batched)]
    result["teacher_forced"] = {
        "prompt_part_max_abs_dnll": max(delta[:PROMPT - 1]),
        "generated_part_abs_dnll": [round(d, 4) for d in delta[PROMPT - 1:]],
        "first_position_over_0.5": next((i - (PROMPT - 1) for i, d in enumerate(delta[PROMPT - 1:],
                                                                        PROMPT - 1) if d > 0.5),
                                        None)}
    print(json.dumps(result, indent=1))
    args.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
