#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice P4's resampled-path bound, v2, from the references alone.

    bounds_resampled_v2.py --truth DIR --resampled DIR --out FILE

v1 held the tower's rows from our resampled 24 kHz clips to the encoder's
BF16 precision bound and failed (lights 0.166, library 0.073): that measured
agreement with one resampler (soxr VHQ, then 16-bit) on an axis the
precision spread does not exercise. v2 measures the truth's own variance on
the resampling axis, written before its native run: transformers' tower in
F32 on each 24 kHz clip resampled to 16 kHz by soxr VHQ and by soxr HQ
(librosa's default; F32 samples, --resampled, audio_gemma4_golden.sh
hf-encode-resampled), each against the truth rows of the committed 16 kHz
clip (--truth, the HF golden's F32 run); the bound on a clip is the worst of
the two: the largest relative RMS and the least row cosine, once.
scipy's resample_poly is printed beside, not part of the bound.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def rows(run: Path, i: int, w: int = 0) -> np.ndarray:
    s = json.loads((run / "settings.json").read_text())
    return np.frombuffer((run / f"embd.{i}.{w}.f32").read_bytes(), "<f4").reshape(
        -1, s["n_embd"]).astype(np.float64)


def compare(a, b):
    rel = math.sqrt(float(((a - b) ** 2).sum()) / float((b ** 2).sum()))
    cos = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))
    return {"rel_rms": rel, "min_row_cosine": float(cos.min())}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--truth", required=True)
    p.add_argument("--resampled", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    truth, resampled = Path(a.truth), Path(a.resampled)
    settings = json.loads((resampled / "settings.json").read_text())
    names = [c["clip"] for c in settings["clips"]]
    out = {"format": "llmp-p4-resampled-bounds/2",
           "rule": "v1 held" + __doc__.split("v1 held", 1)[1].rstrip(), "clips": {}}
    for t, clip in enumerate(["lights", "library"]):
        theirs = rows(truth, t)
        record = {}
        for kind in ("soxr_vhq", "soxr_hq", "poly"):
            record[kind] = compare(rows(resampled, names.index(f"{clip}.{kind}.f32")), theirs)
        bound = {"rel_rms": max(record[k]["rel_rms"] for k in ("soxr_vhq", "soxr_hq")),
                 "min_row_cosine": min(record[k]["min_row_cosine"] for k in ("soxr_vhq", "soxr_hq"))}
        out["clips"][f"{clip}.24k.wav"] = {"truth": f"{clip}.wav#0", "bound": bound,
                                            "references": record}
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
