#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Golden teacher-forced draft scores of llama.cpp's Qwen3.5/3.6 MTP drafter.

Builds ``mtp_logits.cc`` (here, beside this file) against the pinned
release's own headers and libraries inside the llmp-llamacpp-reference image
(``/opt/llama-src``, ``/app``), and runs it on ggml-org/Qwen3.8-27B-GGUF's
``Qwen3.8-27B-Q4_K_M.gguf`` with its ``mtp-Qwen3.8-27B-Q4_0.gguf`` over the
first 128 of P2a's IDs (F1's corpus IDs, the GGUF tokenizer's): the
drafter's float64 log-softmax at every scored position (2..127), its
target's log-probability and top 20. Run only through
``qwen35_mtp_golden.sh`` (the pinned image, GPU, no network, archive
read-only). docs/experiments/m35-qwen38-27b-mtp.
"""

import argparse
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import golden  # noqa: E402

OUTPUT = "mtp_logits.json"
REPO = "ggml-org/Qwen3.8-27B-GGUF@71bc7b627595dc8a91039addd9c791ae548d6747"
TARGET = "Qwen3.8-27B-Q4_K_M.gguf"
DRAFTER = "mtp-Qwen3.8-27B-Q4_0.gguf"
COUNT = 128
TOP_K = 20


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--container", required=True)
    parser.add_argument("--command", required=True)
    parser.add_argument("--hf-root", required=True)
    parser.add_argument("--ids", required=True, help="F1's ids.i32 (little-endian int32)")
    parser.add_argument("--source-pin", required=True)
    args = parser.parse_args()
    out = Path(args.out_dir)
    here = Path(__file__).resolve().parent
    raw = Path(args.ids).read_bytes()
    ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))[:COUNT]
    if len(ids) != COUNT:
        raise SystemExit("fewer IDs than the golden scores")
    binary = Path("/tmp/mtp_logits")
    subprocess.run(["g++", "-std=c++20", "-O2", "-march=armv8-a", "-I/opt/llama-src/include",
                    "-I/opt/llama-src/ggml/include", str(here / "mtp_logits.cc"), "-L/app",
                    "-Wl,-rpath,/app", "-lllama", "-lggml", "-lggml-base", "-o", str(binary)],
                   check=True)
    doc = Path("/tmp/doc.i32")
    doc.write_bytes(struct.pack(f"<{COUNT}i", *ids))
    rows_path = Path("/tmp/rows.jsonl")
    root = Path(args.hf_root) / REPO
    run = subprocess.run([str(binary), "--model", str(root / TARGET), "--mtp", str(root / DRAFTER),
                          "--top-k", str(TOP_K), "--out", str(rows_path), "--n-batch", "512",
                          "--flash-attn", "on", "--", str(doc)],
                         check=True, capture_output=True, text=True)
    settings = json.loads(run.stdout.strip().splitlines()[-1])
    rows = []
    for line in rows_path.read_text().splitlines():
        row = json.loads(line)
        if row["target"] != ids[row["position"]]:
            raise SystemExit(f"position {row['position']}: the dumper scored another token")
        rows.append({"position": row["position"], "target": row["target"],
                     "target_logprob": row["target_logprob"], "top": row["top"]})
    if [r["position"] for r in rows] != list(range(2, COUNT)):
        raise SystemExit("the dumper did not score every position from 2")
    body = {"format": "llmp-p2a-mtp-golden/1", "ids": ids, "settings": settings, "rows": rows}
    (out / OUTPUT).write_text(json.dumps(body, separators=(",", ":")) + "\n")
    checkpoints = [golden.archive_files(args.hf_root, REPO, [TARGET, DRAFTER])]
    golden.write_provenance(
        out, generator="tools/reference/qwen35_mtp_golden.py", command=args.command,
        image=args.container, source_pin=args.source_pin, checkpoints=checkpoints,
        outputs=[OUTPUT],
        inputs={"ids": f"the first {COUNT} IDs of F1's ids.i32 (SHA-256 "
                       f"{hashlib.sha256(raw).hexdigest()}; docs/experiments/m35-qwen38-27b)",
                "dumper": f"tools/reference/mtp_logits.cc (SHA-256 "
                          f"{hashlib.sha256((here / 'mtp_logits.cc').read_bytes()).hexdigest()})"})


if __name__ == "__main__":
    main()
