#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Golden decisions of a Clef GGUF from llama.cpp (slice P1).

llama.cpp v0.6.0 serves the `clef` GGUF arch's own decision head at
``/v1/systemone`` (the GGUF holds backbone and head, the same encodings the
native engine reads). This posts the same Jev requests as
clef_decision_golden.py (its REQUESTS) to a ``llama serve`` started inside
the pinned llmp-llamacpp-reference image, once with flash attention on and
once off (llama.cpp's own variance), and records each answer's
probabilities in the record's option order (noul: true, false; choice:
sorted keys; score: levels). The requests are the upstream golden's as llama.cpp can take
them (gguf_requests: the same upstream records).

With ``--images DIR`` (slice P1c) the requests are the upstream golden's
IMAGE_REQUESTS instead, each image a ``data:image/png;base64,`` URL of its
file in DIR (the server started with the GGUF's ``--mmproj``).

With ``--batches`` it then posts compositions of the requests at once
(slice J1; its ``batched`` step compares an ``-np 4`` server's answers
with the ``-np 1`` run's). Run only through ``clef_gguf_golden.sh``; its ``pack`` step (host Python,
standard library) joins the two runs into ``clef_gguf_golden.json`` with
its provenance.
"""
import argparse
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import clef_decision_golden  # noqa: E402  (its REQUESTS)


def sorted_keys(value):
    """The same JSON value with every object's keys in sorted order."""
    if isinstance(value, dict):
        return {k: sorted_keys(value[k]) for k in sorted(value)}
    if isinstance(value, list):
        return [sorted_keys(v) for v in value]
    return value


def gguf_requests(images=None):
    """The upstream golden's requests as llama.cpp can take them, each the
    same upstream record: a question without instructions states its ID (what
    upstream falls back to; llama.cpp refuses a question without them), and a
    JSON state's keys come pre-sorted (upstream renders them sorted; llama.cpp
    renders them as sent). With `images` (a directory), IMAGE_REQUESTS, each
    image file a base64 PNG data URL."""
    import base64
    out = []
    source = clef_decision_golden.IMAGE_REQUESTS if images else clef_decision_golden.REQUESTS
    for request in source:
        request = json.loads(json.dumps(request))
        if "images" in request:
            request["images"] = [
                "data:image/png;base64," +
                base64.b64encode((Path(images) / name).read_bytes()).decode()
                for name in request["images"]]
        for qid, question in request["questions"].items():
            if not question.get("instructions"):
                question["instructions"] = qid
        if not isinstance(request["state"], str):
            request["state"] = sorted_keys(request["state"])
        out.append(request)
    return out


def post(port, body):
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/systemone",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=600) as response:
        out = json.loads(response.read())
    return out, time.perf_counter() - start


def probabilities(question, answer):
    if answer["type"] == "noul":
        return [answer["noul"], 1.0 - answer["noul"]]
    if answer["type"] == "choice":
        return [answer["probabilities"][k] for k in sorted(question["criteria"])]
    return [answer["probabilities"][str(i)] for i in range(len(question["criteria"]))]


LL_IMAGE = ("llmp-llamacpp-reference:20261103@sha256:"
            "026eefe0816768251e779f52c76dd6bb9d7822e7a17e834a79958cab8ef0044b")
LL_PIN = "llama.cpp v0.6.0 d81235049384534c167caea52b85a694f6103d14 (b11429)"


def pack(args):
    import golden
    runs = {}
    for fa in ("on", "off"):
        runs[fa] = json.loads((Path(args.out_dir) / f"fa-{fa}.json").read_text())
    worst = 0.0
    for a, b in zip(runs["on"]["cases"], runs["off"]["cases"]):
        for pa, pb in zip(a["probabilities"], b["probabilities"]):
            worst = max(worst, max(abs(x - y) for x, y in zip(pa, pb)))
    output = {"generator": "tools/reference/clef_gguf_golden.py", "repo": args.repo,
              "file": args.file, "reference": "llama.cpp /v1/systemone on the GGUF",
              "variance": {"fa_on_vs_off": worst}, "fa_on": runs["on"], "fa_off": runs["off"]}
    name = "clef_gguf_golden.json"
    (Path(args.out_dir) / name).write_text(json.dumps(output, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"variance": output["variance"]}))
    golden.write_provenance(
        args.out_dir, generator="tools/reference/clef_gguf_golden.py", command=args.command,
        image=LL_IMAGE, source_pin=LL_PIN,
        checkpoints=[golden.archive_files(args.hf_root, args.repo,
                                         [args.file] + ([args.mmproj] if args.mmproj else []))],
        outputs=[name], inputs={"requests": clef_decision_golden.IMAGE_REQUESTS
                                if args.images else gguf_requests(),
                                **({"images": {n: golden.sha256_file(Path(args.images) / n)
                                               for n in sorted({i for r in
                                                                clef_decision_golden.IMAGE_REQUESTS
                                                                for i in r.get("images", [])})}}
                                   if args.images else {})})


def variance(args):
    """The reference's spread over more of llama.cpp's own axes (bounds-v3).

    Reads OUT/fa-on.json, OUT/fa-off.json and each OUT/VARIANT.json the
    variants run wrote, and writes OUT/variance-v3.json: the largest
    per-option difference of every pair of runs over the compared requests,
    and the worst of them.
    """
    out = Path(args.out_dir)
    names = ["fa-on", "fa-off"] + args.variants
    runs = {n: json.loads((out / f"{n}.json").read_text()) for n in names}
    pairs = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            worst = 0.0
            for c in args.compared:
                ca, cb = runs[a]["cases"][c], runs[b]["cases"][c]
                for pa, pb in zip(ca["probabilities"], cb["probabilities"]):
                    worst = max(worst, max(abs(x - y) for x, y in zip(pa, pb)))
            pairs[f"{a} vs {b}"] = worst
    per_case = {}
    for c in args.compared:
        worst = 0.0
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                for pa, pb in zip(runs[a]["cases"][c]["probabilities"],
                                  runs[b]["cases"][c]["probabilities"]):
                    worst = max(worst, max(abs(x - y) for x, y in zip(pa, pb)))
        per_case[str(c)] = worst
    result = {"generator": "tools/reference/clef_gguf_golden.py variance", "repo": args.repo,
              "file": args.file, "runs": names, "compared": args.compared, "pairs": pairs,
              "per_case": per_case, "worst": max(pairs.values()),
              "labels": {n: runs[n]["label"] for n in names},
              "seconds": {n: [c["seconds"] for c in runs[n]["cases"]] for n in names}}
    (out / "variance-v3.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"pairs": pairs, "per_case": per_case, "worst": result["worst"]}))


def together(port, requests):
    """Every request posted at once (a barrier releases them), as concurrent
    clients do: with -np 4 llama.cpp's server batches their prompts."""
    results = [None] * len(requests)
    barrier = threading.Barrier(len(requests))

    def one(i):
        barrier.wait()
        results[i] = post(port, requests[i])

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(requests))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def batched(args):
    """llama.cpp's own batched-vs-solo spread (slice J1): OUT/np1.json (the
    requests alone, -np 1) against OUT/np4.json (the same server flags with
    -np 4: each request alone on it, then the compositions posted
    concurrently). Per request (its own record, every option), the largest
    difference of any -np 4 answer, alone or in any composition, from its
    -np 1 answer; written to OUT/batched-j1.json."""
    out = Path(args.out_dir)
    solo = json.loads((out / "np1.json").read_text())
    np4 = json.loads((out / "np4.json").read_text())
    per_case = {}
    observed = {}
    for c, base in enumerate(solo["cases"]):
        answers = [("np4 alone", np4["cases"][c]["probabilities"])]
        for b in np4.get("batched", []):
            if c in b["batch"]:
                answers.append((f"np4 {b['batch']} #{b['repeat']}",
                                b["probabilities"][b["batch"].index(c)]))
        worst, where = 0.0, None
        for name, probs in answers:
            for pa, pb in zip(probs, base["probabilities"]):
                d = max(abs(x - y) for x, y in zip(pa, pb))
                if d > worst:
                    worst, where = d, name
        per_case[str(c)] = worst
        observed[str(c)] = {"answers": len(answers), "worst_at": where}
    result = {"generator": "tools/reference/clef_gguf_golden.py batched", "repo": args.repo,
              "file": args.file, "solo": solo["label"], "batched": np4["label"],
              "per_case": per_case, "observed": observed,
              "seconds": {"np1": [c["seconds"] for c in solo["cases"]],
                          "np4_batches": [{"batch": b["batch"], "seconds": b["seconds"]}
                                          for b in np4.get("batched", [])]}}
    (out / "batched-j1.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"per_case": per_case, "observed": observed}))


def f32truth(args):
    """Slice G4's F32-accumulating truth on the GGUF's own weights: OUT/f32.json
    (-fa off -ctk f32 -ctv f32, -np 1) is T; its own composition spread s_T is
    the largest difference of any OUT/f32np4.json answer (alone or in a
    composition) from T, pooled over the compared requests; |L - T| is the
    arm's llama.cpp fa-on answer (GOLDEN's fa_on) from T, per request.
    Written to OUT/f32-truth.json (prereg-verify.json amendment 8)."""
    out = Path(args.out_dir)
    truth = json.loads((out / "f32.json").read_text())
    np4 = json.loads((out / "f32np4.json").read_text())
    golden = json.loads(Path(args.golden).read_text())

    def worst(a, b):
        return max(max(abs(x - y) for x, y in zip(pa, pb)) for pa, pb in zip(a, b))

    spread, reference, cases = 0.0, {}, {}
    for c in args.compared:
        t = truth["cases"][c]["probabilities"]
        cases[str(c)] = t
        answers = [np4["cases"][c]["probabilities"]]
        answers += [b["probabilities"][b["batch"].index(c)] for b in np4.get("batched", [])
                    if c in b["batch"]]
        spread = max([spread] + [worst(a, t) for a in answers])
        reference[str(c)] = worst(golden["fa_on"]["cases"][c]["probabilities"], t)
    result = {"generator": "tools/reference/clef_gguf_golden.py f32truth", "repo": args.repo,
              "file": args.file, "truth": truth["label"], "spread_run": np4["label"],
              "compared": args.compared, "probabilities": cases, "own_spread": spread,
              "llama_cpp_fa_on_from_truth": reference}
    (out / "f32-truth.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"own_spread": spread, "llama_cpp_fa_on_from_truth": reference}))
    import golden as golden_files
    golden_files.write_provenance(
        out, generator="tools/reference/clef_gguf_golden.py", command=args.command,
        image=LL_IMAGE, source_pin=LL_PIN,
        checkpoints=[golden_files.archive_files(args.hf_root, args.repo, [args.file])],
        outputs=["f32-truth.json"],
        inputs={"requests": clef_decision_golden.IMAGE_REQUESTS if args.images
                else gguf_requests()})


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "f32truth":
        parser = argparse.ArgumentParser()
        for flag in ("--hf-root", "--repo", "--file", "--out-dir", "--golden", "--command"):
            parser.add_argument(flag, required=True)
        parser.add_argument("--compared", type=int, nargs="+", required=True)
        parser.add_argument("--images", default="")  # slice DSF-2: the image set's truth
        f32truth(parser.parse_args(sys.argv[2:]))
        return
    if len(sys.argv) > 1 and sys.argv[1] == "batched":
        parser = argparse.ArgumentParser()
        for flag in ("--repo", "--file", "--out-dir"):
            parser.add_argument(flag, required=True)
        batched(parser.parse_args(sys.argv[2:]))
        return
    if len(sys.argv) > 1 and sys.argv[1] == "variance":
        parser = argparse.ArgumentParser()
        for flag in ("--repo", "--file", "--out-dir"):
            parser.add_argument(flag, required=True)
        parser.add_argument("--compared", type=int, nargs="+", required=True)
        parser.add_argument("--variants", nargs="+", required=True)
        variance(parser.parse_args(sys.argv[2:]))
        return
    if len(sys.argv) > 1 and sys.argv[1] == "pack":
        parser = argparse.ArgumentParser()
        for flag in ("--hf-root", "--repo", "--file", "--out-dir", "--command"):
            parser.add_argument(flag, required=True)
        parser.add_argument("--images", default="")
        parser.add_argument("--mmproj", default="",
                            help="the mmproj the server ran (its archive hash recorded)")
        pack(parser.parse_args(sys.argv[2:]))
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--no-cache-prompt", action="store_true",
                        help="send cache_prompt: false (timing without the slot's prompt cache)")
    parser.add_argument("--batches", default="",
                        help="compositions posted concurrently after the solo runs, e.g. "
                             "'0,1:1,2,3,4' (request indices), each --batch-repeats times")
    parser.add_argument("--batch-repeats", type=int, default=3)
    parser.add_argument("--images", default="",
                        help="IMAGE_REQUESTS with their files from this directory (slice P1c)")
    args = parser.parse_args()
    for _ in range(540):  # the server up within 9 minutes (a 27B GGUF read from the NAS), or it failed
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2)
            break
        except Exception:  # noqa: BLE001 - waiting for the server
            time.sleep(1)
    cases, requests = [], []
    for request in gguf_requests(args.images or None):
        if args.no_cache_prompt:
            request = dict(request, cache_prompt=False)
        post(args.port, request)  # warm
        timed = [post(args.port, request) for _ in range(5)]
        response = timed[-1][0]
        seconds = sorted(t for _, t in timed)[2]  # the median of five
        requests.append(request)
        stored = request
        if "images" in request:  # the files' names, not their data URLs
            stored = dict(request, images=clef_decision_golden.IMAGE_REQUESTS[len(cases)]["images"])
        cases.append({"request": stored, "response": response, "seconds": seconds,
                      "probabilities": [probabilities(request["questions"][q], a)
                                        for q, a in response["answers"].items()]})
    runs = []
    for text in filter(None, args.batches.split(":")):
        batch = [int(i) for i in text.split(",")]
        together(args.port, [requests[i] for i in batch])  # warm
        for r in range(args.batch_repeats):
            start = time.perf_counter()
            results = together(args.port, [requests[i] for i in batch])
            seconds = time.perf_counter() - start
            runs.append({"batch": batch, "repeat": r, "seconds": seconds,
                         "probabilities": [[probabilities(requests[i]["questions"][q], a)
                                            for q, a in response["answers"].items()]
                                           for i, (response, _) in zip(batch, results)]})
    doc = {"label": args.label, "cases": cases}
    if runs:
        doc["batched"] = runs
    Path(args.out).write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    main()
