# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Golden writer for Dsv4EngineTarget.FixedPromptHeadAndGreedyTokensMatchTheReferences.

Turns the rows that docs/experiments/m35-f12-frozen/forced_rows.cc printed
(llama.cpp v0.6.0, teacher-forced; dsv4_forced_rows_golden.sh runs it) into
``dsv4_forced_rows.json`` plus ``provenance.json`` (golden.py).  Standard
library only; runs on the host or in an image.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import golden  # noqa: E402

NAME = "dsv4_forced_rows.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True, help="forced_rows' stdout (JSON lines)")
    ap.add_argument("--forced", required=True, help="comma-separated forced tokens")
    ap.add_argument("--watch", required=True, help="per-row watched ids, 'a,b;c,d;...'")
    ap.add_argument("--hf-root", required=True)
    ap.add_argument("--checkpoint", required=True, help="<org>/<name>@<40-hex>")
    ap.add_argument("--file", action="append", required=True, help="checkpoint file read")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--source-pin", required=True)
    ap.add_argument("--command", required=True)
    ap.add_argument("--arithmetic", required=True, help="the environment that selects the arm")
    args = ap.parse_args()

    forced = [int(t) for t in args.forced.split(",")]
    watch = [[int(t) for t in row.split(",")] for row in args.watch.split(";")]
    rows = [json.loads(line) for line in Path(args.rows).read_text().splitlines() if line]
    if len(rows) != len(forced) or len(watch) != len(forced):
        raise golden.GoldenError("one row, one watch list a forced token")
    out_rows = []
    for index, (row, want) in enumerate(zip(rows, watch)):
        if row["row"] != index or sorted(int(k) for k in row["watch"]) != sorted(want):
            raise golden.GoldenError(f"row {index} does not hold the watched ids {want}")
        out_rows.append({"row": index, "argmax": row["argmax"], "top": row["top"],
                         # Printed at %.6f, the harness' full precision.
                         "watch": [{"id": i, "logit": row["watch"][str(i)]} for i in want]})
    out = Path(args.out_dir)
    (out / NAME).write_text(json.dumps(
        {"format": "llmp-forced-rows/1", "prompt": "Tokens(0, 1285)", "forced": forced,
         "arithmetic": args.arithmetic, "rows": out_rows}, indent=1) + "\n")
    golden.write_provenance(
        out, generator="tools/reference/dsv4_forced_rows_golden.py", command=args.command,
        image=args.image, source_pin=args.source_pin, outputs=[NAME],
        checkpoints=[golden.archive_files(args.hf_root, args.checkpoint, args.file)],
        inputs={"prompt": "seed[(i + i / 7) % 7] for i in 0..1284, seed = 2 818 5279 529 7001 563 42",
                "forced": forced, "watch": watch, "n_ctx": 4096, "n_ubatch": 512,
                "flash_attn": "on", "kv": "f16"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
