#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""The frozen P0 bridge's own spread on the Qwen2 FP16 control (G1c).

The bridge (upstream GGML's graph on the same FP16 fixture) recorded the
control's logits twice: with fusion and without (fp16-logits-{fused,unfused}
.f32le, 76 rows; fp16-heldout-{fused,unfused}.f32le, 577 rows; vocabulary
151,936, little-endian F32, row-major). The two arms differ only in reduction
order, so their difference is the reference's own variance on that axis.
ComponentRunnerQwen2Gpu.FrozenFp16ControlIsBitExact holds the native rows to
the bridge within that spread (docs/experiments/m35-gpt-oss-120b/README.md,
section 4b; prereg-g1c-qwen2-fp16.json).

    qwen2_oracle_spread.py ORACLE_DIR

Prints, per pair, the largest absolute logit difference, its row, and the
number of rows whose argmax differs, as one JSON object.
"""
import array
import json
import pathlib
import sys

VOCAB = 151936


def rows(path: pathlib.Path):
    data = array.array("f")
    with path.open("rb") as f:
        data.frombytes(f.read())
    if sys.byteorder != "little":
        data.byteswap()
    if len(data) % VOCAB:
        raise SystemExit(f"{path}: not whole rows of {VOCAB}")
    return [data[i:i + VOCAB] for i in range(0, len(data), VOCAB)]


def argmax(row) -> int:
    return max(range(len(row)), key=row.__getitem__)


def spread(a_path: pathlib.Path, b_path: pathlib.Path) -> dict:
    a, b = rows(a_path), rows(b_path)
    if len(a) != len(b):
        raise SystemExit(f"{a_path} and {b_path} differ in rows")
    worst, worst_row, flips = 0.0, -1, 0
    per_row = []
    for r, (x, y) in enumerate(zip(a, b)):
        gap = max(abs(p - q) for p, q in zip(x, y))
        per_row.append(round(gap, 6))
        if gap > worst:
            worst, worst_row = gap, r
        flips += argmax(x) != argmax(y)
    return {"rows": len(a), "max_abs_logit_difference": worst, "row": worst_row,
            "argmax_differs": flips, "per_row_max": per_row}


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    d = pathlib.Path(sys.argv[1])
    out = {
        "control": spread(d / "fp16-logits-fused.f32le", d / "fp16-logits-unfused.f32le"),
        "heldout": spread(d / "fp16-heldout-fused.f32le", d / "fp16-heldout-unfused.f32le"),
    }
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
