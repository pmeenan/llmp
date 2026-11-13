#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice P3a's vision goldens: llama.cpp mtmd's encoder rows and image-prompt scores.

``llamacpp_mtmd_vision`` (tools/reference/llamacpp_mtmd_vision.cc) encodes
committed images with an archived mmproj GGUF (its rows, image by image)
and, given a prompt, scores every text position after a text row, teacher
forced, with the images' rows decoded as mtmd_helper_eval_chunks decodes
them. This script packs runs into goldens and measures mtmd's own spread.

    vision_mtmd_golden.py pack-encoder --repo ORG/NAME@REV --files F... --hf-root DIR
                          --run DIR --settings FILE --name NAME... --inputs-dir DIR
                          --input NAME... --out-dir DIR --golden FILE --image IMAGE@DIGEST
                          --source-pin PIN --binary-sha256 HEX --command TEXT
    vision_mtmd_golden.py pack-logits (the same, plus --prompt FILE)
    vision_mtmd_golden.py encoder-variance --run NAME=DIR... --reference NAME --images N --out FILE
    vision_mtmd_golden.py logits-variance --run NAME=DIR... --reference NAME --near-tie X --out FILE
    vision_mtmd_golden.py encoder-bounds --variance FILE --name NAME... --factor X --out FILE
    vision_mtmd_golden.py logits-bounds --variance FILE... --factor X --out FILE

``pack-encoder`` writes, for the run's image i, ``embd.<name i>`` F32
[rows, n_embd]. ``pack-logits`` writes ``ids`` I32 [n] (image rows hold the
placeholder's ID), ``images`` I32 [images, 2] (each image's first row and
rows), and per scored position ``positions``, ``target``,
``target_logprob``, ``top_ids`` and ``top_logprob`` (float64 log-softmax
over the whole vocabulary), as slice I3's golden does; the images' encoder
rows are not stored again (their SHA-256 is in the settings: the native
side injects its own tower's rows).

``encoder-variance`` compares each run's rows with the reference run's,
image by image: the largest |difference|, the RMS difference relative to
the reference's RMS, and the least per-row cosine similarity.
``logits-variance`` is slice I3's comparison (gemma3_mtmd_golden.compare).
``encoder-bounds`` (slice P3b-1b) writes per-image tower bounds from an
``encoder-variance`` report: ``max_rel_rms`` the factor times the largest
relative RMS of any run against the reference, ``min_row_cosine`` one less
the factor times the largest (1 - least row cosine). ``logits-bounds``
(P3b-1b) writes logits bounds from ``logits-variance`` reports: each
statistic the factor times its worst over every pair of every report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gemma3_mtmd_golden as i3  # noqa: E402
import golden  # noqa: E402

GENERATOR = "tools/reference/vision_mtmd_golden.py"
BINARY_SOURCE = "tools/reference/llamacpp_mtmd_vision.cc"


def settings_of(path: Path) -> dict:
    return json.loads(path.read_text().strip().splitlines()[-1])


def embd(directory: Path, i: int) -> bytes:
    return (directory / f"embd.{i}.f32").read_bytes()


def image_chunks(settings: dict) -> list[dict]:
    return [c for c in settings["chunks"] if c["type"] == "image"]


def inputs_record(args) -> dict:
    record = {}
    for name in args.input:
        record[name] = {"path": f"{args.inputs_repo_dir}/{name}",
                        "sha256": golden.sha256_file(Path(args.inputs_dir) / name)}
    record["binary"] = {"source": args.binary_source or BINARY_SOURCE,
                        "sha256": args.binary_sha256}
    return record


def provenance(args, settings: dict, extra_inputs: dict | None = None) -> None:
    repo, files = args.repo, args.files
    inputs = inputs_record(args)
    inputs["settings"] = settings
    if extra_inputs:
        inputs.update(extra_inputs)
    golden.write_provenance(
        Path(args.out_dir), generator=GENERATOR, command=args.command, image=args.image,
        source_pin=args.source_pin, checkpoints=[golden.archive_files(args.hf_root, repo, files)],
        outputs=[args.golden], inputs=inputs)


def run_pack_encoder(args) -> int:
    run = Path(args.run)
    settings = settings_of(Path(args.settings))
    chunks = image_chunks(settings)
    if len(chunks) != len(args.name):
        raise SystemExit("one name an image")
    n_embd = settings["n_embd"]
    tensors = []
    for i, (name, chunk) in enumerate(zip(args.name, chunks)):
        data = embd(run, i)
        if len(data) != 4 * n_embd * chunk["rows"]:
            raise SystemExit(f"image {i}'s rows do not fill [rows, n_embd]")
        tensors.append((f"embd.{name}", "F32", [chunk["rows"], n_embd], data))
        # The fitted image a transformers run fed its tower (--write-pixels),
        # U8 [height, width, 3]: a native run feeds the same pixels.
        pixels = run / f"pixels.{i}.u8"
        if pixels.exists():
            w, h = settings["images"][i]["fitted"]
            raw = pixels.read_bytes()
            if len(raw) != w * h * 3:
                raise SystemExit(f"image {i}'s pixels are not its fitted size")
            tensors.append((f"pixels.{name}", "U8", [h, w, 3], raw))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    i3.write_safetensors(out / args.golden, tensors,
                         {"settings": json.dumps(settings, sort_keys=True)})
    provenance(args, settings)
    return 0


def run_pack_logits(args) -> int:
    run = Path(args.run)
    settings = settings_of(Path(args.settings))
    rows = [json.loads(line) for line in (run / "rows.jsonl").read_text().splitlines()]
    ids_bytes = (run / "ids.i32").read_bytes()
    ids = list(struct.unpack(f"<{len(ids_bytes) // 4}i", ids_bytes))
    k = len(rows[0]["top"])
    if any(len(r["top"]) != k for r in rows):
        raise SystemExit("rows of unequal top K")
    chunks = image_chunks(settings)
    n_embd = settings["n_embd"]
    tensors = [
        ("ids", "I32", [len(ids)], struct.pack(f"<{len(ids)}i", *ids)),
        ("images", "I32", [len(chunks), 2],
         struct.pack(f"<{2 * len(chunks)}i", *[v for c in chunks for v in (c["first"], c["rows"])])),
    ]
    digests = []
    for i, chunk in enumerate(chunks):
        data = embd(run, i)
        if len(data) != 4 * n_embd * chunk["rows"]:
            raise SystemExit(f"image {i}'s rows do not fill [rows, n_embd]")
        digests.append(hashlib.sha256(data).hexdigest())
    settings["embd_sha256"] = digests
    tensors += [
        ("positions", "I32", [len(rows)], struct.pack(f"<{len(rows)}i", *[r["position"] for r in rows])),
        ("target", "I32", [len(rows)], struct.pack(f"<{len(rows)}i", *[r["target"] for r in rows])),
        ("target_logprob", "F64", [len(rows)],
         struct.pack(f"<{len(rows)}d", *[r["target_logprob"] for r in rows])),
        ("top_ids", "I32", [len(rows), k],
         struct.pack(f"<{len(rows) * k}i", *[t[0] for r in rows for t in r["top"]])),
        ("top_logprob", "F64", [len(rows), k],
         struct.pack(f"<{len(rows) * k}d", *[t[1] for r in rows for t in r["top"]])),
    ]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    i3.write_safetensors(out / args.golden, tensors,
                         {"settings": json.dumps(settings, sort_keys=True)})
    prompt = Path(args.prompt)
    provenance(args, settings, {"prompt": {"path": f"{args.inputs_repo_dir}/{prompt.name}",
                                           "sha256": golden.sha256_file(prompt)}})
    return 0


def floats(data: bytes) -> list[float]:
    return list(struct.unpack(f"<{len(data) // 4}f", data))


def run_encoder_variance(args) -> int:
    runs = {}
    for item in args.run:
        name, _, directory = item.partition("=")
        runs[name] = Path(directory)
    ref = runs[args.reference]
    report = {"format": "llmp-p3a-encoder-variance/1", "reference": args.reference, "pairs": {}}
    for name, directory in runs.items():
        if name == args.reference:
            continue
        images = []
        for i in range(args.images):
            a, b = floats(embd(directory, i)), floats(embd(ref, i))
            if len(a) != len(b) or len(a) % args.width:
                raise SystemExit(f"{name}: image {i}'s rows differ in size")
            diff = [x - y for x, y in zip(a, b)]
            rms_ref = math.sqrt(sum(y * y for y in b) / len(b))
            rms = math.sqrt(sum(d * d for d in diff) / len(diff))
            cos = 1.0
            for r in range(len(a) // args.width):
                xa = a[r * args.width:(r + 1) * args.width]
                xb = b[r * args.width:(r + 1) * args.width]
                dot = sum(p * q for p, q in zip(xa, xb))
                na = math.sqrt(sum(p * p for p in xa))
                nb = math.sqrt(sum(q * q for q in xb))
                cos = min(cos, dot / (na * nb) if na > 0 and nb > 0 else 1.0)
            images.append({"image": i, "max_abs": max(abs(d) for d in diff),
                           "rel_rms": rms / rms_ref, "min_row_cosine": cos,
                           "reference_rms": rms_ref})
        report["pairs"][f"{name}_vs_{args.reference}"] = images
    Path(args.out).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


def run_encoder_bounds(args) -> int:
    variance_text = Path(args.variance).read_text()
    variance = json.loads(variance_text)
    images = {}
    for i, name in enumerate(args.name):
        rms = max(pair[i]["rel_rms"] for pair in variance["pairs"].values())
        gap = max(1.0 - pair[i]["min_row_cosine"] for pair in variance["pairs"].values())
        images[name] = {"mtmd_worst_rel_rms": rms, "mtmd_worst_cosine_gap": gap,
                        "max_rel_rms": args.factor * rms,
                        "min_row_cosine": 1.0 - args.factor * gap}
    report = {"format": "llmp-p3b1b-bounds/1", "factor": args.factor, "images": images,
              "reference": variance["reference"], "pairs": sorted(variance["pairs"]),
              "variance_sha256": hashlib.sha256(variance_text.encode()).hexdigest(),
              "rule": "per image: max_rel_rms = factor x mtmd's largest relative RMS against "
                      "its reference run over its other encoder geometries; min_row_cosine = "
                      "1 - factor x its largest (1 - least row cosine); written before the "
                      "first native run of the tower (prereg.json)"}
    Path(args.out).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


def run_logits_bounds(args) -> int:
    worst = {"mean_abs_nll_diff": 0.0, "p99_abs_nll_diff": 0.0, "mean_topk_diff": 0.0,
             "p99_topk_diff": 0.0, "hard": 0}
    sources, near_tie, references, floors = {}, None, set(), set()
    for path in args.variance:
        text = Path(path).read_text()
        report = json.loads(text)
        sources[path] = {"sha256": hashlib.sha256(text.encode()).hexdigest(),
                         "pairs": sorted(report["pairs"])}
        references.add(report["reference"])
        # /1 reports predate the top-32 floor (2026-11-13): never mixed
        # with floored ones.
        floors.add(report.get("topk_floor"))
        if near_tie is not None and report["near_tie"] != near_tie:
            raise SystemExit("the reports' near ties differ")
        near_tie = report["near_tie"]
        for pair in report["pairs"].values():
            worst["mean_abs_nll_diff"] = max(worst["mean_abs_nll_diff"], pair["abs_nll_diff"]["mean"])
            worst["p99_abs_nll_diff"] = max(worst["p99_abs_nll_diff"], pair["abs_nll_diff"]["p99"])
            worst["mean_topk_diff"] = max(worst["mean_topk_diff"],
                                          pair["topk_max_abs_logprob_diff"]["mean"])
            worst["p99_topk_diff"] = max(worst["p99_topk_diff"],
                                         pair["topk_max_abs_logprob_diff"]["p99"])
            worst["hard"] = max(worst["hard"], pair["hard_mismatches"])
    if len(references) != 1:
        raise SystemExit("the reports name other reference runs")
    if len(floors) != 1:
        raise SystemExit("the reports' top-32 floors differ")
    out = {"format": "llmp-p3b1b-logits-bounds/2", "factor": args.factor, "sources": sources,
           "topk_floor": floors.pop(),
           "mtmd_worst": worst,
           "logits": {"mean_abs_nll_diff": args.factor * worst["mean_abs_nll_diff"],
                      "p99_abs_nll_diff": args.factor * worst["p99_abs_nll_diff"],
                      "mean_topk_diff": args.factor * worst["mean_topk_diff"],
                      "p99_topk_diff": args.factor * worst["p99_topk_diff"],
                      "max_hard_mismatches": int(args.factor * worst["hard"]),
                      "near_tie": near_tie, "reference": references.pop()}}
    Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


def run_logits_variance(args) -> int:
    runs = {}
    for item in args.run:
        name, _, directory = item.partition("=")
        d = Path(directory)
        ids_bytes = (d / "ids.i32").read_bytes()
        runs[name] = {"rows": [json.loads(x) for x in (d / "rows.jsonl").read_text().splitlines()],
                      "ids": list(struct.unpack(f"<{len(ids_bytes) // 4}i", ids_bytes)),
                      "embd": b"".join(embd(d, i) for i in range(args.images))}
    ref = runs[args.reference]
    report = {"format": "llmp-p3a-logits-variance/2", "topk_floor": i3.TOPK_FLOOR,
              "reference": args.reference,
              "near_tie": args.near_tie, "pairs": {}}
    for name, run in runs.items():
        if name == args.reference:
            continue
        if run["ids"] != ref["ids"]:
            raise SystemExit(f"{name}: other prompt IDs")
        report["pairs"][f"{name}_vs_{args.reference}"] = {
            "embd_bytes_equal": run["embd"] == ref["embd"],
            **i3.compare(run["rows"], ref["rows"], args.near_tie)}
    Path(args.out).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("pack-encoder", "pack-logits"):
        p = sub.add_parser(mode)
        for name in ("repo", "hf-root", "run", "settings", "inputs-dir", "inputs-repo-dir",
                     "out-dir", "golden", "image", "source-pin", "binary-sha256", "command"):
            p.add_argument(f"--{name}", required=True)
        p.add_argument("--files", nargs="+", required=True)
        # The generator's own source when it is not the mtmd binary (P3a-3's
        # transformers golden: vision_hf_gemma4_golden.py).
        p.add_argument("--binary-source")
        p.add_argument("--input", nargs="+", required=True)
        p.add_argument("--name", nargs="+", required=mode == "pack-encoder")
        if mode == "pack-logits":
            p.add_argument("--prompt", required=True)
    p = sub.add_parser("encoder-variance")
    p.add_argument("--run", action="append", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--images", type=int, required=True)
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("encoder-bounds")
    p.add_argument("--variance", required=True)
    p.add_argument("--name", nargs="+", required=True)
    p.add_argument("--factor", type=float, required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("logits-bounds")
    p.add_argument("--variance", nargs="+", required=True)
    p.add_argument("--factor", type=float, required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("logits-variance")
    p.add_argument("--run", action="append", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--images", type=int, required=True)
    p.add_argument("--near-tie", type=float, required=True)
    p.add_argument("--out", required=True)
    args = parser.parse_args()
    return {"pack-encoder": run_pack_encoder, "pack-logits": run_pack_logits,
            "encoder-variance": run_encoder_variance, "encoder-bounds": run_encoder_bounds,
            "logits-bounds": run_logits_bounds,
            "logits-variance": run_logits_variance}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
