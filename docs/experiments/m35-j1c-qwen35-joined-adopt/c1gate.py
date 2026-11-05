#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice J1c's lone-prompt (C1) check (prereg-j1c.json c1_rule), run by
../m35-j1b-qwen35-joined-quality/arms.py against one runtime arm:

    c1gate.py --ids IDS [--slots 12] [--runs 5]

A warm phase of SLOTS lone 1-token literal completions, each of a distinct
1,024-ID prompt (a literal completion reuses no branch, so each lands on its
own empty slot and every slot plans the lone 1,024-row prompt step), then
RUNS lone 1-token completions of 1,024 IDs. Writes LLMP_ARM_OUT/c1.json:
every wall, the warm phase's first (a cold plan) and the measured median.
"""
import argparse
import json
import os
import pathlib
import statistics
import struct
import time
import urllib.request

STRIDE = 1024


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", type=pathlib.Path, required=True)
    parser.add_argument("--slots", type=int, default=12)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    base, model = os.environ["LLMP_BASE"], os.environ["LLMP_MODEL"]
    raw = args.ids.read_bytes()
    ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))
    count = len(ids) // STRIDE
    prompts = [ids[i * STRIDE:(i + 1) * STRIDE] for i in range(count)]

    def one(prompt: list[int]) -> float:
        body = {"model": model, "prompt": prompt, "max_tokens": 1, "temperature": 0}
        request = urllib.request.Request(base + "/v1/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        started = time.monotonic()
        with urllib.request.urlopen(request, timeout=600) as response:
            response.read()
        return time.monotonic() - started

    warm = [one(prompts[i % count]) for i in range(args.slots)]
    measured = [one(prompts[(args.slots + i) % count]) for i in range(args.runs)]
    result = {"warm_s": warm, "cold_first_s": warm[0], "measured_s": measured,
              "median_s": statistics.median(measured)}
    print(json.dumps(result), flush=True)
    pathlib.Path(os.environ["LLMP_ARM_OUT"], "c1.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
