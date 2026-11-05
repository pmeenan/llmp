#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Concurrent /v1/systemone requests against a server, C1, C2 and C4.

Posts the upstream golden's Jev requests (docs/experiments/m35-p1-clef-decision/
golden/clef_decision_golden.json, each with its questions in upstream's
order) to MODEL at URL: first each alone (C1, the solo answers), then in
waves of 2 and of 4 concurrent requests (each wave every request once,
rotated), several rounds. Prints, as JSON, each concurrency's wall time a
wave and a request, and the largest per-option probability difference of
any concurrent answer from that request's solo answer. Standard library
only:

  systemone_concurrency.py URL MODEL [ROUNDS]
"""
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

GOLDEN = (Path(__file__).resolve().parents[2] / "docs/experiments/m35-p1-clef-decision/golden/"
          "clef_decision_golden.json")


def body(case, model):
    request = dict(case["request"])
    asked = request["questions"]
    request["questions"] = {q["question_id"]: asked[q["question_id"]] for q in case["questions"]}
    request["model"] = model
    return json.dumps(request).encode()


def post(url, data):
    req = urllib.request.Request(url + "/v1/systemone", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.loads(response.read())


def probabilities(answer):
    if answer["type"] == "noul":
        return [answer["noul"]]
    return [answer["probabilities"][k] for k in sorted(answer["probabilities"])]


def main():
    url, model = sys.argv[1], sys.argv[2]
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    cases = json.loads(GOLDEN.read_text())["cases"]
    bodies = [body(c, model) for c in cases]
    post(url, bodies[0])  # warm
    solo, solo_seconds = [], []
    for data in bodies:
        start = time.perf_counter()
        solo.append(post(url, data))
        solo_seconds.append(time.perf_counter() - start)
    out = {"model": model, "requests": len(bodies), "solo_seconds": solo_seconds,
           "solo_total_seconds": sum(solo_seconds)}
    for width in (1, 2, 4):
        worst, waves = 0.0, []
        for r in range(rounds):
            order = [(r + i) % len(bodies) for i in range(len(bodies))]
            for w in range(0, len(order), width):
                wave = order[w:w + width]
                results = [None] * len(wave)

                def run(k, index):
                    results[k] = post(url, bodies[index])
                threads = [threading.Thread(target=run, args=(k, i)) for k, i in enumerate(wave)]
                start = time.perf_counter()
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                waves.append({"requests": len(wave), "seconds": time.perf_counter() - start})
                for k, index in enumerate(wave):
                    for qid, answer in results[k]["answers"].items():
                        a, b = probabilities(answer), probabilities(solo[index]["answers"][qid])
                        worst = max(worst, max(abs(x - y) for x, y in zip(a, b)))
        total = sum(w["seconds"] for w in waves)
        out[f"c{width}"] = {"waves": len(waves), "total_seconds": total,
                            "seconds_a_request": total / sum(w["requests"] for w in waves),
                            "worst_vs_solo": worst}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
