#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Golden dequantized PQ2_0 rows from PrismML's own llama.cpp fork.

Runs ``prism_dequant`` (images/prism/prism_dequant.cpp: the fork's gguf reader
and the fork's GGML type-traits ``to_float``, fork commit
d7b28968306207fd176e7ff10796ccb6be607865) on real tensors of
prism-ml/Ternary-Bonsai-27B-gguf's ``Ternary-Bonsai-27B-PQ2_0.gguf`` (GGUF type
142) and writes 64 consecutive output features from the middle of each as F32
rows. Run only through ``pq2_decode_golden.sh`` (the pinned prism image, no
network, archive read-only, no GPU).
"""

import argparse
import json
import struct
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import decode_golden_json  # noqa: E402
import golden  # noqa: E402

OUTPUT = "pq2_decode.json"
ROWS = 64
REPO = "prism-ml/Ternary-Bonsai-27B-gguf@86e89f34c93201c3dfd5e5880fedb0022fc7e34d"
FILE = "Ternary-Bonsai-27B-PQ2_0.gguf"
TENSORS = ["blk.0.attn_qkv.weight", "blk.0.ffn_down.weight", "blk.0.ffn_gate.weight",
           "token_embd.weight", "output.weight"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--container", required=True)
    parser.add_argument("--command", required=True)
    parser.add_argument("--hf-root", required=True)
    args = parser.parse_args()
    out = Path(args.out_dir)
    path = Path(args.hf_root) / REPO / FILE

    cases = []
    for name in TENSORS:
        raw = out / "tmp.f32"
        # First a 1-row call to learn the shape, then the window.
        probe = subprocess.run(["prism_dequant", str(path), name, "0", "1", str(raw)],
                               check=True, capture_output=True, text=True)
        info = json.loads(probe.stdout)
        ne0, ne1 = info["ne"]
        first = (ne1 // 2 // ROWS) * ROWS if ne1 > ROWS else 0
        rows = min(ROWS, ne1)
        run = subprocess.run(["prism_dequant", str(path), name, str(first), str(rows), str(raw)],
                             check=True, capture_output=True, text=True)
        info = json.loads(run.stdout)
        data = raw.read_bytes()
        assert len(data) == rows * ne0 * 4
        key = name.replace(".", "_")
        cases.append({"name": key, "tensor": name, "type": info["type"],
                      "type_name": info["type_name"], "blck_size": info["blck_size"],
                      "type_size": info["type_size"], "ne": info["ne"], "first_row": first,
                      "rows": rows, "file": FILE, "repo": REPO,
                      **decode_golden_json.hashed_case(key, data)})
        print(key, info, flush=True)
        raw.unlink()
    (out / OUTPUT).write_text(json.dumps({
        "format": "llmp-c9-hashed-golden/1",
        "reference": "prism-b12128-d7b2896 gguf reader + ggml type traits to_float; rows are "
                     "(output feature, input feature); sha256 is of the F32 little-endian "
                     "row-major output bytes",
        "sample_rule": decode_golden_json.SAMPLE_RULE,
        "cases": cases}, indent=1) + "\n")
    golden.write_provenance(
        out, generator="tools/reference/pq2_decode_golden.py", command=args.command,
        image=args.container,
        source_pin="PrismML-Eng/llama.cpp prism-b12128-d7b2896 "
                   "d7b28968306207fd176e7ff10796ccb6be607865 (archive sha256 bae7bf2c...)",
        checkpoints=[golden.archive_files(args.hf_root, REPO, [FILE])],
        outputs=[OUTPUT])


if __name__ == "__main__":
    main()
