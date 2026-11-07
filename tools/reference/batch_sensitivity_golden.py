#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice VQ's golden: llama.cpp's own batch sensitivity on the served Gemma GGUFs.

A speculative verify scores a slot's next rows in one multi-row step; a
plain decode scores them one at a time. The kernels differ (GGML's one-row
and multi-row paths), so the logits differ by the model's sensitivity to
arithmetic order. ``batch_sensitivity`` (tools/reference/batch_sensitivity.cc)
measures that sensitivity in the reference itself: llama.cpp scores the same
2,048 token IDs teacher-forced once one token a decode and once in ubatches
of 4 (under its window-sized sliding cache, --swa-full 0, the geometry of
llmpalooza's ring, and again with a cell a position, --swa-full 1, this
release's default: two cache geometries of the reference, whose difference is
its own spread),
and summarizes KL(single || batched), argmax changes and "hard" changes
(the single row's top-1 margin above 0.5 nats) over two regions of
positions: below the 1,024-token sliding window, and across the window and
llmpalooza's sliding ring's wrap. verify_equivalence_gpu_test holds
llmpalooza's verify-against-decode statistics to these, per region, under
the bounds in docs/experiments/m35-vq-verify-equivalence/bounds.json.

    batch_sensitivity_golden.py pack --hf-root DIR --ids IDS.i32 --passage FILE
        --model NAME=REPO@REV/FILE=WINDOW.json=FULL.json... --out-dir DIR --image IMAGE@DIGEST
        --source-pin PIN --dumper FILE.cc --command TEXT

    batch_sensitivity_golden.py pack-rowcount --hf-root DIR --golden DIR --ids IDS.i32
        --model NAME=REPO@REV/FILE=ROWCOUNT.json... --out-dir DIR --dumper FILE.cc --command TEXT

With ``--ubatch-per-model`` (slice X3, docs/experiments/m35-x3-pdl-verify),
the models may run at different ubatches (a model name per ubatch, such as
``e4b-k4`` and ``e4b-k8``): each model's record holds its ``ubatch`` and the
shared ``settings`` do not; ``--tokenizer`` names the IDs' tokenizer checkpoint
when no model is ``gemma3``.

``pack-rowcount`` adds ``row_count.json`` (``llmp-row-count/1``: per model,
at each probe position, the largest |logit difference| between the first two
rows of a 2-row and a 4-row probe over the same history, their KL and whether
they are bit-identical) beside the golden directory's ``batch_sensitivity.json``
(copied unchanged) and rewrites ``provenance.json`` for both outputs, keeping
the earlier record's checkpoints and inputs.

``pack`` writes ``batch_sensitivity.json`` (``llmp-batch-sensitivity/1``:
``ids``, ``settings``, and per model its checkpoint, each region's
statistics under the window-sized sliding cache (``regions``) and under a
cell a position (``swa_full_regions``)) and ``provenance.json``.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import golden  # noqa: E402

GENERATOR = "tools/reference/batch_sensitivity_golden.py"
GOLDEN = "batch_sensitivity.json"
ROW_COUNT = "row_count.json"
PASSAGE = "docs/experiments/m35-vq-verify-equivalence/inputs/passage.txt"


def run_pack(args) -> int:
    raw = Path(args.ids).read_bytes()
    if len(raw) % 4 or not raw:
        raise SystemExit("the IDs file is not int32s")
    ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))
    models, checkpoints, settings = {}, [], None
    for spec in args.model:
        name, location, window_run, full_run = spec.split("=", 3)
        org, name_at_revision, file = location.split("/", 2)
        repo_at_revision = f"{org}/{name_at_revision}"
        results = {}
        for geometry, run, swa in (("window", window_run, False), ("full", full_run, True)):
            result = json.loads(Path(run).read_text().strip().splitlines()[-1])
            if result["rows"] > len(ids) or result["swa_full"] is not swa:
                raise SystemExit(f"{name} {geometry}: more rows than the IDs or another geometry")
            keys = ("rows", "near_tie", "n_ctx", "flash_attn") if args.ubatch_per_model else (
                "rows", "ubatch", "near_tie", "n_ctx", "flash_attn")
            these = {k: result[k] for k in keys}
            if args.ubatch_per_model and results and result["ubatch"] != results["window"]["ubatch"]:
                raise SystemExit(f"{name}: its geometries ran at different ubatches")
            if settings is None:
                settings = these
            elif settings != these:
                raise SystemExit(f"{name} ran under other settings: {these} against {settings}")
            results[geometry] = result
        models[name] = {"checkpoint": repo_at_revision, "file": file,
                        "n_vocab": results["window"]["n_vocab"],
                        "regions": results["window"]["regions"],
                        "swa_full_regions": results["full"]["regions"]}
        if args.ubatch_per_model:
            models[name]["ubatch"] = results["window"]["ubatch"]
        record = golden.archive_files(args.hf_root, repo_at_revision, [file])
        if record not in checkpoints:  # one checkpoint at several ubatches (X3)
            checkpoints.append(record)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    document = {"format": "llmp-batch-sensitivity/1", "ids": ids[:settings["rows"]],
                "settings": settings, "models": models}
    (out / GOLDEN).write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    golden.write_provenance(
        out, generator=GENERATOR, command=args.command, image=args.image,
        source_pin=args.source_pin, checkpoints=checkpoints, outputs=[GOLDEN],
        inputs={"passage": {"path": PASSAGE, "sha256": golden.sha256_file(Path(args.passage))},
                "ids": {"tokenizer": args.tokenizer or models.get("gemma3", {}).get("checkpoint"),
                        "sha256": golden.sha256_file(Path(args.ids))},
                "dumper": {"source": "tools/reference/batch_sensitivity.cc",
                           "sha256": golden.sha256_file(Path(args.dumper))}})
    return 0


def run_pack_rowcount(args) -> int:
    source = Path(args.golden)
    previous = json.loads((source / "provenance.json").read_text())
    if golden.sha256_file(source / GOLDEN) != previous["outputs"][GOLDEN]["sha256"]:
        raise SystemExit(f"{GOLDEN} is not the bytes its provenance records")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / GOLDEN).write_bytes((source / GOLDEN).read_bytes())
    models, checkpoints = {}, {c["repo"] + "@" + c["revision"]: c for c in previous["checkpoints"]}
    settings = None
    for spec in args.model:
        name, location, run = spec.split("=", 2)
        org, name_at_revision, file = location.split("/", 2)
        repo_at_revision = f"{org}/{name_at_revision}"
        result = json.loads(Path(run).read_text().strip().splitlines()[-1])
        these = {k: result[k] for k in ("n_ctx", "flash_attn", "swa_full", "chunk")}
        if settings is None:
            settings = these
        elif settings != these:
            raise SystemExit(f"{name} ran under other settings: {these} against {settings}")
        models[name] = {"checkpoint": repo_at_revision, "file": file,
                        "positions": result["positions"]}
        if repo_at_revision not in checkpoints:
            checkpoints[repo_at_revision] = golden.archive_files(args.hf_root, repo_at_revision,
                                                                 [file])
    document = {"format": "llmp-row-count/1", "probes": [2, 4], "settings": settings,
                "models": models}
    (out / ROW_COUNT).write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    inputs = dict(previous.get("inputs", {}))
    if golden.sha256_file(Path(args.ids)) != inputs.get("ids", {}).get("sha256"):
        raise SystemExit("the IDs are not the golden's")
    inputs["rowcount_dumper"] = {"source": "tools/reference/batch_sensitivity.cc",
                                 "sha256": golden.sha256_file(Path(args.dumper)),
                                 "note": "the source that wrote row_count.json; inputs.dumper "
                                         "is the earlier source that wrote batch_sensitivity.json"}
    golden.write_provenance(
        out, generator=GENERATOR, command=previous["command"] + "; then " + args.command,
        image=previous["image"], source_pin=previous["source_pin"],
        checkpoints=list(checkpoints.values()), outputs=[GOLDEN, ROW_COUNT], inputs=inputs)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--hf-root", required=True)
    p.add_argument("--ids", required=True)
    p.add_argument("--passage", required=True)
    p.add_argument("--model", action="append", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--source-pin", required=True)
    p.add_argument("--dumper", required=True)
    p.add_argument("--command", required=True)
    p.add_argument("--ubatch-per-model", action="store_true")
    p.add_argument("--tokenizer")
    r = sub.add_parser("pack-rowcount")
    r.add_argument("--hf-root", required=True)
    r.add_argument("--golden", required=True)
    r.add_argument("--ids", required=True)
    r.add_argument("--model", action="append", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--dumper", required=True)
    r.add_argument("--command", required=True)
    args = parser.parse_args()
    return run_pack(args) if args.mode == "pack" else run_pack_rowcount(args)


if __name__ == "__main__":
    sys.exit(main())
