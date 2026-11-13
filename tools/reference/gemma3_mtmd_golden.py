#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice I3's golden: llama.cpp mtmd's teacher-forced scores on Gemma 3 4B QAT with an image.

The engine's embedding injection (docs/engine.md, "Injected rows") takes an
encoder's rows in place of the token embeddings of an image's placeholder
rows, attends among them bidirectionally and scores the text after them.
Until llmpalooza has its own vision tower, the rows come from llama.cpp's:
``llamacpp_mtmd`` (tools/reference/llamacpp_mtmd.cc) encodes the committed
image with the archived ``mmproj-model-f16-4B.gguf``, decodes the prompt
through the helper ``mtmd_helper_eval_chunks`` uses (non-causal image rows
for Gemma 3) and scores every text position after a text row, teacher
forced. This script packs one such run into the golden and measures
llama.cpp's own spread across its settings.

    gemma3_mtmd_golden.py image --out FILE.png
    gemma3_mtmd_golden.py pack --hf-root DIR --run DIR --settings FILE --image-file FILE
                           --prompt FILE --out-dir DIR --image IMAGE@DIGEST --source-pin PIN
                           --binary-sha256 HEX --command TEXT
    gemma3_mtmd_golden.py variance --run NAME=DIR... --reference NAME --near-tie X --out FILE
    gemma3_mtmd_golden.py bounds --variance FILE --template FILE --prereg FILE --out FILE

``image`` writes the committed input, a 448x336 RGB PNG drawn by a fixed rule
(no randomness): a white background, a red circle on the left, a blue square
in the middle and a green triangle on the right.

``pack`` writes ``gemma3_mtmd.safetensors`` and ``provenance.json``:
``ids`` I32 [n] (image rows hold the placeholder ``<image_soft_token>``'s
ID), ``image`` I32 [2] (first row, rows), ``embd`` F32 [rows, n_embd] (the
encoder's rows, injected unscaled, as llama.cpp's graph takes raw
embeddings), and per scored position ``positions`` I32 [m], ``target`` I32
[m], ``target_logprob`` F64 [m], ``top_ids`` I32 [m, K], ``top_logprob``
F64 [m, K] (float64 log-softmax over the whole vocabulary).

``variance`` compares every run with the reference run, per scored
position: whether the argmaxes agree (or are a near tie: each run's
log-probability of the other's argmax within ``near_tie`` of its own top 1,
with the other's argmax in its top K), |target log-probability difference|,
and the largest |log-probability difference| over the reference's top K.
It also checks that every run's encoder rows are the same bytes.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import zlib
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import golden  # noqa: E402

REPO = "ggml-org/gemma-3-4b-it-qat-GGUF@bbcac0d065076c47042838c0675c602411b0dd4c"
FILES = ["gemma-3-4b-it-qat-Q4_0.gguf", "mmproj-model-f16-4B.gguf"]
GENERATOR = "tools/reference/gemma3_mtmd_golden.py"
GOLDEN = "gemma3_mtmd.safetensors"
WIDTH, HEIGHT = 448, 336


def draw() -> bytes:
    """The committed image's RGB rows, by a fixed rule."""
    pixels = bytearray()
    for y in range(HEIGHT):
        pixels.append(0)  # PNG filter type 0 for the row
        for x in range(WIDTH):
            r, g, b = 255, 255, 255
            # A red circle, centre (80, 168), radius 56.
            if (x - 80) ** 2 + (y - 168) ** 2 <= 56 * 56:
                r, g, b = 220, 30, 30
            # A blue square, 112 wide, centred at (224, 168).
            elif 168 <= x < 280 and 112 <= y < 224:
                r, g, b = 30, 60, 210
            # A green triangle, apex (368, 104), base y = 232 from x 304 to 432.
            elif 104 <= y <= 232 and abs(x - 368) <= (y - 104) / 2:
                r, g, b = 30, 170, 60
            pixels += bytes((r, g, b))
    return bytes(pixels)


def write_png(path: Path) -> None:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + kind + data +
                struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))
    header = struct.pack(">IIBBBBB", WIDTH, HEIGHT, 8, 2, 0, 0, 0)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
           chunk(b"IDAT", zlib.compress(draw(), 9)) + chunk(b"IEND", b""))
    path.write_bytes(png)


def write_safetensors(path: Path, tensors: list[tuple[str, str, list[int], bytes]],
                      metadata: dict[str, str]) -> None:
    header: dict = {"__metadata__": metadata}
    offset = 0
    for name, dtype, shape, data in tensors:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    blob = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    blob += b" " * ((8 - len(blob) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        for _, _, _, data in tensors:
            f.write(data)


def load_run(directory: Path) -> dict:
    rows = [json.loads(line) for line in (directory / "rows.jsonl").read_text().splitlines()]
    ids_bytes = (directory / "ids.i32").read_bytes()
    ids = list(struct.unpack(f"<{len(ids_bytes) // 4}i", ids_bytes))
    return {"rows": rows, "ids": ids, "embd": (directory / "embd.f32").read_bytes()}


def run_image(args) -> int:
    write_png(Path(args.out))
    return 0


def run_pack(args) -> int:
    run = load_run(Path(args.run))
    settings = json.loads(Path(args.settings).read_text().strip().splitlines()[-1])
    rows = run["rows"]
    k = len(rows[0]["top"])
    if any(len(r["top"]) != k for r in rows):
        raise SystemExit("rows of unequal top K")
    n_embd, image_rows = settings["n_embd"], settings["image_rows"]
    if len(run["embd"]) != 4 * n_embd * image_rows:
        raise SystemExit("the encoder rows do not fill [rows, n_embd]")
    tensors = [
        ("ids", "I32", [len(run["ids"])], struct.pack(f"<{len(run['ids'])}i", *run["ids"])),
        ("image", "I32", [2], struct.pack("<2i", settings["image_first"], image_rows)),
        ("embd", "F32", [image_rows, n_embd], run["embd"]),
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
    write_safetensors(out / GOLDEN, tensors, {"settings": json.dumps(settings, sort_keys=True)})
    image_sha = golden.sha256_file(Path(args.image_file))
    prompt_sha = golden.sha256_file(Path(args.prompt))
    golden.write_provenance(
        out, generator=GENERATOR, command=args.command, image=args.image,
        source_pin=args.source_pin,
        checkpoints=[golden.archive_files(args.hf_root, REPO, FILES)],
        outputs=[GOLDEN],
        inputs={"image_file": {"path": "docs/experiments/m35-i3-embedding-injection/inputs/shapes.png",
                               "sha256": image_sha},
                "prompt": {"path": "docs/experiments/m35-i3-embedding-injection/inputs/prompt.txt",
                           "sha256": prompt_sha},
                "binary": {"source": "tools/reference/llamacpp_mtmd.cc",
                           "sha256": args.binary_sha256},
                "settings": settings})
    return 0


def quantile(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, round(q * (len(s) - 1)))]


# The top-32 statistic's floor: a tail token below -20 nats is agreement,
# not quality.
TOPK_FLOOR = -20.0


def compare(a: list[dict], b: list[dict], near_tie: float) -> dict:
    """Run `a` against the reference run `b`, position by position."""
    if [r["position"] for r in a] != [r["position"] for r in b]:
        raise SystemExit("runs score different positions")
    nll, topk, hard, ties = [], [], 0, 0
    for x, y in zip(a, b):
        nll.append(abs(x["target_logprob"] - y["target_logprob"]))
        mine = {t[0]: t[1] for t in x["top"]}
        theirs = {t[0]: t[1] for t in y["top"]}
        # Both sides floored at TOPK_FLOOR (protocol amendment,
        # orchestrator, 2026-11-13; docs/workflow.md).
        topk.append(max(abs(max(mine[i], TOPK_FLOOR) - max(lp, TOPK_FLOOR))
                        for i, lp in theirs.items() if i in mine)
                    if any(i in mine for i in theirs) else math.inf)
        ax, ay = x["top"][0][0], y["top"][0][0]
        if ax != ay:
            tie = (ay in mine and ax in theirs and x["top"][0][1] - mine[ay] <= near_tie and
                   y["top"][0][1] - theirs[ax] <= near_tie)
            ties += tie
            hard += not tie
    return {"rows": len(a), "hard_mismatches": hard, "near_ties": ties,
            "abs_nll_diff": {"mean": sum(nll) / len(nll), "p99": quantile(nll, 0.99), "max": max(nll)},
            "topk_max_abs_logprob_diff": {"mean": sum(topk) / len(topk), "p99": quantile(topk, 0.99),
                                          "max": max(topk)}}


def run_variance(args) -> int:
    runs = {}
    for item in args.run:
        name, _, directory = item.partition("=")
        runs[name] = load_run(Path(directory))
    ref = runs[args.reference]
    report = {"format": "llmp-i3-reference-variance/1", "reference": args.reference,
              "near_tie": args.near_tie, "pairs": {}}
    for name, run in runs.items():
        if name == args.reference:
            continue
        if run["ids"] != ref["ids"]:
            raise SystemExit(f"{name}: other prompt IDs")
        report["pairs"][f"{name}_vs_{args.reference}"] = {
            "embd_bytes_equal": run["embd"] == ref["embd"],
            **compare(run["rows"], ref["rows"], args.near_tie)}
    Path(args.out).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


def run_bounds(args) -> int:
    """Apply the pre-registered I3 2x worst reference-spread rule verbatim."""
    variance_path = Path(args.variance)
    variance = json.loads(variance_path.read_text())
    template = json.loads(Path(args.template).read_text())
    pairs = list(variance["pairs"].values())
    expected = {f"{name}_vs_on512" for name in
                ("off512", "on16", "off16", "on7", "off7", "on512b")}
    if set(variance["pairs"]) != expected or variance["near_tie"] != 0.05:
        raise SystemExit("expected the six pre-registered comparisons at near_tie 0.05")
    metrics = {
        "mean_abs_nll_diff": ("abs_nll_diff", "mean"),
        "p99_abs_nll_diff": ("abs_nll_diff", "p99"),
        "mean_topk_diff": ("topk_max_abs_logprob_diff", "mean"),
        "p99_topk_diff": ("topk_max_abs_logprob_diff", "p99"),
    }
    limits = {name: 2 * max(pair[group][stat] for pair in pairs)
              for name, (group, stat) in metrics.items()}
    limits["max_hard_mismatches"] = 2 * max(pair["hard_mismatches"] for pair in pairs)
    template["format"] = "llmp-i3-injection-bounds/d3a-1"
    template["written"] = "D3a v0.9.0 reference; mechanically derived under prereg-d3a-mtmd.json"
    template["provenance"] = {
        "reference": "llama.cpp v0.9.0 cd959bae99ff4bed22bef2604f45241c09bbb8c8",
        "variance_sha256": golden.sha256_file(variance_path),
        "prereg_sha256": golden.sha256_file(Path(args.prereg)),
        "formula": "each bound = exactly 2 times the worst statistic across all six reference pairs",
        "generator": "tools/reference/gemma3_mtmd_golden.py bounds",
    }
    for key in ("solo", "batched"):
        template[key].update(limits)
        template[key]["why"] = template["provenance"]["formula"]
    template["controls"]["no_injection_must_exceed"] = "the solo mean_abs_nll_diff bound"
    template["controls"]["causal_image_must_exceed_mean_abs_nll_diff"] = limits["mean_abs_nll_diff"]
    template["controls"]["causal_image_why"] = "unchanged I3-v2 rule: must exceed the solo mean bound"
    Path(args.out).write_text(json.dumps(template, indent=1) + "\n")
    print(json.dumps(limits, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("image")
    p.add_argument("--out", required=True)
    p = sub.add_parser("pack")
    for name in ("hf-root", "run", "settings", "image-file", "prompt", "out-dir", "image",
                 "source-pin", "binary-sha256", "command"):
        p.add_argument(f"--{name}", required=True)
    p = sub.add_parser("variance")
    p.add_argument("--run", action="append", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--near-tie", type=float, required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("bounds")
    for name in ("variance", "template", "prereg", "out"):
        p.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    return {"image": run_image, "pack": run_pack, "variance": run_variance, "bounds": run_bounds}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
